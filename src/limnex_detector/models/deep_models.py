"""
models/deep_models.py

The two sequence members over the raw URL string: the character CNN and the
character Transformer. Both are ensemble MEMBERS alongside the RandomForest
and CatBoost.

This is the inference side only: a member is LOADED from its single model
file (weights, architecture, encoder manifest, and the batch size it was
evaluated with) and scores URLs. Training is not part of this package.

Layout:

- _build_char_cnn / _build_char_transformer -- the torch architectures.
- _CharSequenceModel -- the shared BaseModel wrapper: encoding via
  URLCharEncoder, batched inference, single-file persistence, capability
  declarations.
- CharCNNModel / CharTransformerModel -- the concrete families.

Capability declarations (both families):
- `required_view = "url"` -- the representation seam (models/views.py).
- `supports_feature_importance = False` -- exactly the case base.py documents.

Explainability:
- CNN: max-pool tracing (`top_ngrams`) -- each pooled feature is one filter
  firing at one concrete character n-gram.
- Transformer: gradient x embedding character saliency (`char_saliency`).
  Attention maps are deliberately NOT offered as explanations -- attention
  weights are not faithful attributions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .base import BaseModel
from .char_encoding import URLCharEncoder
from .views import URL

#: Inference batch size when a model file does not record one.
DEFAULT_BATCH_SIZE = 256

# --------------------------------------------------------------------------- #
# Architectures                                                                #
# --------------------------------------------------------------------------- #

#: CNN architecture hyperparameters.
DEFAULT_ARCH: Dict[str, object] = {
    "embed_dim": 64,
    "num_filters": 128,
    "kernel_sizes": (3, 4, 5, 6),
    "fc_dim": 256,
    "dropout_pooled": 0.4,
    "dropout_fc": 0.3,
}

#: T1 architecture: 2-layer pre-norm encoder, d=128, 4 heads, learned
#: positions, [CLS] pooling (deliberately NOT max-pool -- diversity from the
#: CNN's "present anywhere" view is the whole point). ~0.3M parameters.
DEFAULT_TRANSFORMER_ARCH: Dict[str, object] = {
    "d_model": 128,
    "n_layers": 2,
    "n_heads": 4,
    "ffn_dim": 256,
    "dropout_embed": 0.1,
    "dropout_block": 0.2,
    "max_positions": 161,      # url-char-v1 max_len (160) + [CLS]
}

# --------------------------------------------------------------------------- #
# Net builders (lazy torch imports keep torch optional)                        #
# --------------------------------------------------------------------------- #

def _build_char_cnn(vocab_size: int, arch: Dict[str, object]):
    """Parallel multi-kernel char-CNN emitting one logit per URL."""
    import torch
    from torch import nn

    class CharCNN(nn.Module):

        def __init__(self) -> None:
            super().__init__()
            kernel_sizes = tuple(arch["kernel_sizes"])
            embed_dim = int(arch["embed_dim"])
            num_filters = int(arch["num_filters"])
            fc_dim = int(arch["fc_dim"])

            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.convs = nn.ModuleList(
                nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes
            )
            self.norms = nn.ModuleList(
                nn.BatchNorm1d(num_filters) for _ in kernel_sizes
            )
            self.dropout_pooled = nn.Dropout(float(arch["dropout_pooled"]))
            self.fc = nn.Linear(num_filters * len(kernel_sizes), fc_dim)
            self.dropout_fc = nn.Dropout(float(arch["dropout_fc"]))
            self.head = nn.Linear(fc_dim, 1)

        def branch_activations(self, ids):
            """Per-kernel conv activations (before pooling) -- the hook
            explainability traces n-grams through."""
            x = self.embedding(ids).transpose(1, 2)       # (B, E, L)
            return [
                torch.relu(norm(conv(x)))                 # (B, F, L-k+1)
                for conv, norm in zip(self.convs, self.norms)
            ]

        def forward(self, ids):                           # ids: (B, L) int64
            pooled = [
                activation.max(dim=2).values              # (B, F)
                for activation in self.branch_activations(ids)
            ]
            z = self.dropout_pooled(torch.cat(pooled, dim=1))
            z = self.dropout_fc(torch.relu(self.fc(z)))
            return self.head(z).reshape(-1)               # logits (B,)

    return CharCNN()


def _build_char_transformer(vocab_size: int, arch: Dict[str, object]):
    """Pre-norm char Transformer encoder with [CLS] pooling (T1)."""
    import torch
    from torch import nn

    class CharTransformer(nn.Module):

        def __init__(self) -> None:
            super().__init__()
            d_model = int(arch["d_model"])
            self.cls_id = vocab_size            # one id past the encoder vocab
            self.embedding = nn.Embedding(vocab_size + 1, d_model, padding_idx=0)
            self.positions = nn.Embedding(int(arch["max_positions"]), d_model)
            self.embed_dropout = nn.Dropout(float(arch["dropout_embed"]))
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=int(arch["n_heads"]),
                dim_feedforward=int(arch["ffn_dim"]),
                dropout=float(arch["dropout_block"]),
                activation="gelu",
                batch_first=True,
                norm_first=True,                # stable from scratch, no warmup games
            )
            # enable_nested_tensor=False: keeps the padded-path implementation,
            # which is the deterministic-friendly one under our seeding policy.
            self.encoder = nn.TransformerEncoder(
                layer, int(arch["n_layers"]), enable_nested_tensor=False
            )
            self.final_norm = nn.LayerNorm(d_model)
            self.head_dropout = nn.Dropout(float(arch["dropout_block"]))
            self.head = nn.Linear(d_model, 1)

        def forward(self, ids):                           # ids: (B, L) int64
            batch, length = ids.shape
            if length + 1 > self.positions.num_embeddings:
                raise ValueError(
                    f"sequence of {length}+[CLS] exceeds max_positions="
                    f"{self.positions.num_embeddings}; encoder and arch disagree."
                )
            cls = torch.full((batch, 1), self.cls_id, dtype=ids.dtype,
                             device=ids.device)
            x = torch.cat([cls, ids], dim=1)              # (B, 1+L)
            pad_mask = x.eq(0)                            # PAD only; CLS id != 0
            h = self.embedding(x) + self.positions.weight[: x.shape[1]].unsqueeze(0)
            h = self.embed_dropout(h)
            h = self.encoder(h, src_key_padding_mask=pad_mask)
            z = self.final_norm(h[:, 0])                  # the [CLS] slot
            return self.head(self.head_dropout(z)).reshape(-1)

    return CharTransformer()


# --------------------------------------------------------------------------- #
# Shared BaseModel wrapper                                                     #
# --------------------------------------------------------------------------- #

class _CharSequenceModel(BaseModel):
    """Shared wrapper for character-sequence families (CNN, Transformer).

    Subclasses declare `_MODEL_NAME`, `_DEFAULT_ARCH`, and `_build_net`;
    encoding, batched inference and single-file persistence are common.
    """

    supports_feature_importance = False   # sequence models (see base.py)
    required_view = URL                   # consume the raw `url` column

    _MODEL_NAME: str = ""                 # subclass responsibility
    _DEFAULT_ARCH: Dict[str, object] = {}

    def __init__(
        self,
        encoder: Optional[URLCharEncoder] = None,
        arch: Optional[Dict[str, object]] = None,
        config: Optional[Dict[str, object]] = None,
    ) -> None:
        """
        `config` is the run record stored in the model file; inference reads
        only its `batch_size` (the batches the model is scored in). Loaded
        models always live on CPU.
        """
        self._encoder = encoder if encoder is not None else URLCharEncoder()
        self._arch = dict(arch) if arch is not None else dict(self._DEFAULT_ARCH)
        self._config: Dict[str, object] = dict(config or {"batch_size": DEFAULT_BATCH_SIZE})
        batch_size = int(self._config.get("batch_size", DEFAULT_BATCH_SIZE))
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        self._batch_size = batch_size
        self._net = None

    # -- subclass hooks ------------------------------------------------- #

    @staticmethod
    def _build_net(vocab_size: int, arch: Dict[str, object]):
        raise NotImplementedError

    @staticmethod
    def _restore_arch(arch: Dict[str, object]) -> Dict[str, object]:
        """Rebuilds arch types lost to JSON-safe serialisation (e.g. tuples)."""
        return dict(arch)

    # -- BaseModel surface ---------------------------------------------- #

    @property
    def name(self) -> str:
        return self._MODEL_NAME

    @classmethod
    def _urls_of(cls, X: pd.DataFrame) -> List[str]:
        """The url view is a frame carrying the raw `url` column."""
        if "url" not in X.columns:
            raise ValueError(
                f"{cls.__name__} consumes the 'url' view: the input frame must "
                f"carry a 'url' column (route it through models.views.select_view)."
            )
        return X["url"].astype(str).tolist()

    def _fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} is load-only: training is not part of this package."
        )

    def _encode(self, urls: List[str]) -> np.ndarray:
        """(n, max_len) uint8 id matrix. uint8 is exact for the 96-id vocabulary;
        a vocabulary that does not fit is refused rather than wrapped."""
        if self._encoder.vocab_size > np.iinfo(np.uint8).max + 1:
            raise ValueError(
                f"uint8 id storage holds a vocabulary of at most 256, but the "
                f"encoder declares {self._encoder.vocab_size}."
            )
        ids = np.empty((len(urls), self._encoder.max_len), dtype=np.uint8)
        for index, url in enumerate(urls):
            ids[index] = self._encoder.encode(url)
        return ids

    def _predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Sigmoid probabilities in input order, scored in batches of the
        model's recorded batch size, on the device the network lives on."""
        import torch

        if self._net is None:
            raise RuntimeError(f"{self._MODEL_NAME} has no network loaded.")
        ids = self._encode(self._urls_of(X))
        device = next(self._net.parameters()).device
        self._net.eval()
        outputs: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(ids), self._batch_size):
                batch = torch.from_numpy(ids[start: start + self._batch_size].astype(np.int64))
                logits = self._net(batch.to(device)).reshape(-1)
                outputs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(outputs) if outputs else np.empty(0)

    # -- persistence: one self-contained file --------------------------- #

    def save(self, path: Union[str, Path]) -> None:
        import torch

        if not self._is_fitted or self._net is None:
            raise RuntimeError(f"{self.name} has no network; nothing to save.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        json_safe_arch = {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in self._arch.items()
        }
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in self._net.state_dict().items()},
                "arch": json_safe_arch,
                "encoder_manifest": self._encoder.to_manifest(),
                "config": dict(self._config),
                "threshold": float(self._threshold),
                "trained_on_device": getattr(self, "_trained_on_device", "unknown"),
            },
            path,
        )

    @classmethod
    def load(cls, path: Union[str, Path]):
        import torch

        # weights_only=True: the file holds tensors and plain values only, so
        # loading it can never run code. map_location="cpu": a model trained on
        # any backend loads and scores here.
        bundle = torch.load(Path(path), map_location="cpu", weights_only=True)
        encoder = URLCharEncoder.from_manifest(bundle["encoder_manifest"])
        arch = cls._restore_arch(bundle["arch"])
        model = cls(encoder=encoder, arch=arch, config=bundle["config"])
        model._net = cls._build_net(encoder.vocab_size, arch)
        model._net.load_state_dict(bundle["state_dict"])
        model._net.eval()
        model._threshold = float(bundle["threshold"])
        model._trained_on_device = bundle.get("trained_on_device", "unknown")
        model._is_fitted = True
        return model


# --------------------------------------------------------------------------- #
# Concrete families                                                            #
# --------------------------------------------------------------------------- #

class CharCNNModel(_CharSequenceModel):
    """Char-CNN over raw URLs, conforming to the BaseModel contract."""

    _MODEL_NAME = "char_cnn"
    _DEFAULT_ARCH = DEFAULT_ARCH

    @staticmethod
    def _build_net(vocab_size: int, arch: Dict[str, object]):
        return _build_char_cnn(vocab_size, arch)

    @staticmethod
    def _restore_arch(arch: Dict[str, object]) -> Dict[str, object]:
        arch = dict(arch)
        arch["kernel_sizes"] = tuple(arch["kernel_sizes"])
        return arch

    def top_ngrams(self, url: str, top_k: int = 5) -> List[dict]:
        """
        The strongest-firing character n-grams for one URL: for each kernel
        size, the top_k (n-gram, activation, position) triples via max-pool
        tracing -- each pooled feature is one filter's max activation at one
        concrete window of the encoded URL.
        """
        import torch

        if self._net is None:
            raise RuntimeError("char_cnn has no trained network.")
        ids = torch.from_numpy(self._encoder.encode(url)[None, :].astype(np.int64))
        self._net.eval()
        results: List[dict] = []
        with torch.no_grad():
            branches = self._net.branch_activations(ids)
        for kernel_size, activation in zip(self._arch["kernel_sizes"], branches):
            per_filter_max, per_filter_pos = activation[0].max(dim=1)  # (F,)
            order = torch.argsort(per_filter_max, descending=True)[:top_k]
            for filter_index in order.tolist():
                position = int(per_filter_pos[filter_index])
                results.append({
                    "kernel_size": int(kernel_size),
                    "filter": filter_index,
                    "position": position,
                    "ngram": url[position: position + int(kernel_size)],
                    "activation": float(per_filter_max[filter_index]),
                })
        return sorted(results, key=lambda r: r["activation"], reverse=True)


class CharTransformerModel(_CharSequenceModel):
    """Char Transformer over raw URLs."""

    _MODEL_NAME = "char_transformer"
    _DEFAULT_ARCH = DEFAULT_TRANSFORMER_ARCH

    @staticmethod
    def _build_net(vocab_size: int, arch: Dict[str, object]):
        return _build_char_transformer(vocab_size, arch)

    def char_saliency(self, url: str) -> List[dict]:
        """
        Gradient x embedding character attribution for one URL: which
        characters drove this score. The faithful explanation surface for
        the Transformer -- attention maps are deliberately NOT offered
        (unfaithful). Positions past
        max_len follow the encoder's head+tail truncation, so scores map
        to the encoded window of the URL.
        """
        import torch

        if self._net is None:
            raise RuntimeError("char_transformer has no trained network.")
        self._net.eval()
        ids = torch.from_numpy(self._encoder.encode(url)[None, :].astype(np.int64))

        captured: Dict[str, object] = {}

        def hook(_module, _inputs, output):
            output.retain_grad()
            captured["embeddings"] = output

        handle = self._net.embedding.register_forward_hook(hook)
        try:
            logit = self._net(ids).reshape(())
            self._net.zero_grad(set_to_none=True)
            logit.backward()
        finally:
            handle.remove()

        embeddings = captured["embeddings"]                    # (1, 1+L, d)
        saliency = (embeddings.grad * embeddings).abs().sum(-1)[0, 1:]  # drop CLS
        n = min(len(url), self._encoder.max_len)
        scores = saliency[:n].detach().cpu().numpy()
        return [
            {"position": i, "char": url[i], "score": float(s)}
            for i, s in enumerate(scores)
        ]
