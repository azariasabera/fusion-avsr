"""The joint AVSR model: per-stream projections -> fusion (concat or reliability-gated) -> CTC head + decoder.

Streams and fusion type come from the config, so every system of the
ablation is the same class:
    A      audio                              (single stream, no fusion)
    V      appearance + landmark              concat
    B      audio + appearance                 concat
    C      audio + appearance + landmark      concat
    Fusion audio + appearance + landmark      gated

Module graph (d = ``d_model``):
    each stream (B, T, D_m) -> Linear + LayerNorm -> (B, T, d)
    SNR head (when audio is used): per-frame MLP on the projected audio ->
        7 SNR classes; the clip prediction is the masked mean over frames and
        is supervised by the known SNR of the drawn audio variant
    fusion:
        concat: Linear over the concatenated streams -> (B, T, d)
        gated:  g_t = softmax(W [A_t; V_t; L_t; r_t]) over streams, where r_t
                is the SNR head's per-frame softmax (detached, so the SNR
                head learns only from its own label); F_t = sum_m g_m,t X_m,t
    post-fusion Transformer encoder (context for CTC) -> CTC head
    Transformer decoder over the post-fusion output -> next-token logits

Modality dropout (training only): each stream of each clip is dropped with
its own probability (at least one stream is always kept). In evaluation,
streams listed in ``eval_drop`` are dropped for every clip. A
dropped stream is zeroed and, in the gated model, its gate logit is set to
-inf, so its weight is exactly 0.

Token ids: SentencePiece ids are 0..V-1. Index V is the CTC blank in the CTC
head and the start/end-of-sentence token in the decoder.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from fusion_avsr.encoders.landmark import LandmarkEncoder

STREAM_DIMS = {"audio": 1024, "appearance": 768, "landmark": 512}
NUM_SNR_CLASSES = 7


class SinusoidalPositions(nn.Module):
    """Adds fixed sinusoidal position encodings to a ``(B, T, d)`` sequence."""

    def __init__(self, d_model: int, max_len: int = 4000) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        table = torch.zeros(max_len, d_model)
        table[:, 0::2] = torch.sin(position * div)
        table[:, 1::2] = torch.cos(position * div)
        self.register_buffer("table", table, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.table[: x.shape[1]].to(x.dtype)


class FusionModel(nn.Module):
    """Projections, SNR head, fusion, post-fusion encoder, CTC head and decoder."""

    def __init__(
        self,
        streams: Sequence[str],
        fusion: str,
        vocab_size: int,
        d_model: int = 256,
        num_heads: int = 4,
        post_layers: int = 2,
        decoder_layers: int = 4,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        modality_dropout: Union[float, Mapping[str, float]] = 0.1,
        landmark_checkpoint: Optional[str] = None,
        loss_weights: Sequence[float] = (0.7, 0.3, 0.1),
        label_smoothing: float = 0.1,
        aux_landmark_ctc: float = 0.0,
    ) -> None:
        """Args:
            streams: Subset of ``("audio", "appearance", "landmark")``.
            fusion: ``"concat"`` or ``"gated"`` (ignored for one stream).
            vocab_size: SentencePiece vocabulary size V.
            d_model: Shared feature size after projection.
            num_heads, post_layers, decoder_layers, ffn_dim, dropout:
                Transformer sizes.
            modality_dropout: Drop probability in training, one value for
                all streams or a ``{stream: probability}`` mapping.
            landmark_checkpoint: GRID-pretrained landmark weights (if the
                landmark stream is used); ``None`` = random init.
            loss_weights: ``(ce, ctc, snr)`` weights of the total loss.
            label_smoothing: For the decoder's cross-entropy.
            aux_landmark_ctc: Weight of an extra CTC loss on the landmark
                stream alone (0 = off). It gives the landmark encoder a
                gradient even when the gate assigns it almost no weight.
        """
        super().__init__()
        if fusion not in ("concat", "gated"):
            raise ValueError(f"fusion must be concat or gated, got {fusion!r}")
        self.streams = list(streams)
        self.fusion = fusion
        self.vocab_size = vocab_size
        self.blank = self.sos_eos = vocab_size
        if isinstance(modality_dropout, (int, float)):
            modality_dropout = {s: float(modality_dropout) for s in self.streams}
        modality_dropout = dict(modality_dropout)
        self.drop_probs = [float(modality_dropout.get(s, 0.0)) for s in self.streams]
        # Set by the evaluation code: streams dropped for every clip (e.g. ("appearance",)).
        self.eval_drop: Tuple[str, ...] = ()
        self.loss_weights = tuple(loss_weights)
        self.label_smoothing = label_smoothing
        self.aux_landmark_ctc = aux_landmark_ctc if "landmark" in streams else 0.0
        # Set by the training loop: run the landmark encoder without gradients (early epochs).
        self.freeze_landmark = False

        self.landmark_encoder = LandmarkEncoder(landmark_checkpoint) if "landmark" in self.streams else None
        self.projections = nn.ModuleDict({
            s: nn.Sequential(nn.Linear(STREAM_DIMS[s], d_model), nn.LayerNorm(d_model)) for s in self.streams
        })
        self.snr_head = (
            nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Linear(128, NUM_SNR_CLASSES))
            if "audio" in self.streams else None
        )
        num_streams = len(self.streams)
        if num_streams > 1 and fusion == "gated":
            extra = NUM_SNR_CLASSES if self.snr_head is not None else 0
            self.gate = nn.Linear(num_streams * d_model + extra, num_streams)
        elif num_streams > 1:
            self.concat = nn.Linear(num_streams * d_model, d_model)

        self.positions = SinusoidalPositions(d_model)
        self.post_fusion = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, num_heads, ffn_dim, dropout, batch_first=True),
            post_layers, enable_nested_tensor=False,
        )
        self.ctc_head = nn.Linear(d_model, vocab_size + 1)
        self.landmark_ctc_head = nn.Linear(d_model, vocab_size + 1) if self.aux_landmark_ctc > 0 else None
        self.token_embedding = nn.Embedding(vocab_size + 1, d_model)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, num_heads, ffn_dim, dropout, batch_first=True), decoder_layers,
        )
        self.decoder_head = nn.Linear(d_model, vocab_size + 1)

    def _drop_streams(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """``(B, S)`` bool, True = stream kept. In evaluation only ``eval_drop`` streams are dropped."""
        present = torch.ones(batch_size, len(self.streams), dtype=torch.bool, device=device)
        if not self.training:
            for s in self.eval_drop:
                present[:, self.streams.index(s)] = False
            return present
        if len(self.streams) == 1 or max(self.drop_probs) <= 0:
            return present
        probs = torch.tensor(self.drop_probs, device=device)
        present = torch.rand(batch_size, len(self.streams), device=device) >= probs
        none_left = ~present.any(dim=1)
        keep = torch.randint(len(self.streams), (batch_size,), device=device)
        present[none_left, keep[none_left]] = True
        return present

    def encode(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Fuse the streams and run the post-fusion encoder.

        Returns:
            ``memory`` (B, T, d), ``mask`` (B, T) True for real frames,
            ``ctc_logits`` (B, T, V+1), ``snr_logits`` (B, 7) or None, and
            ``gate`` (B, T, S) or None, ``aux_ctc_logits`` (B, T, V+1) from
            the landmark stream alone or None.
        """
        lengths = batch["lengths"]
        device = self.ctc_head.weight.device
        num_frames = max(int(lengths.max()), 1)
        mask = torch.arange(num_frames, device=device)[None, :] < lengths.to(device)[:, None]

        features = {}
        for s in ("audio", "appearance"):
            if s in self.streams:
                features[s] = batch[s][:, :num_frames].float()
        if self.landmark_encoder is not None:
            with torch.no_grad() if self.freeze_landmark else nullcontext():
                features["landmark"] = self.landmark_encoder(batch["patches"], batch["coords"], lengths).features
        projected = [self.projections[s](features[s]) for s in self.streams]
        aux_ctc_logits = None
        if self.landmark_ctc_head is not None:
            aux_ctc_logits = self.landmark_ctc_head(projected[self.streams.index("landmark")])

        snr_logits, frame_snr = None, None
        if self.snr_head is not None:
            frame_logits = self.snr_head(projected[self.streams.index("audio")])  # (B, T, 7)
            weights = mask.unsqueeze(-1).to(frame_logits.dtype)
            snr_logits = (frame_logits * weights).sum(1) / weights.sum(1).clamp(min=1)
            frame_snr = frame_logits.softmax(-1).detach()

        present = self._drop_streams(len(lengths), device)
        stacked = torch.stack(projected, dim=2) * present[:, None, :, None].to(projected[0].dtype)  # (B, T, S, d)
        gate = None
        if len(self.streams) == 1:
            fused = stacked[:, :, 0]
        elif self.fusion == "gated":
            gate_input = stacked.flatten(2)
            if frame_snr is not None:
                gate_input = torch.cat([gate_input, frame_snr.to(gate_input.dtype)], dim=-1)
            logits = self.gate(gate_input).float().masked_fill(~present[:, None, :], float("-inf"))
            gate = logits.softmax(-1)
            fused = (gate.unsqueeze(-1).to(stacked.dtype) * stacked).sum(2)
        else:
            fused = self.concat(stacked.flatten(2))

        memory = self.post_fusion(self.positions(fused), src_key_padding_mask=~mask)
        return {"memory": memory, "mask": mask, "ctc_logits": self.ctc_head(memory),
                "snr_logits": snr_logits, "gate": gate, "aux_ctc_logits": aux_ctc_logits}

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Encode, decode with teacher forcing, and compute the losses.

        Returns:
            ``encode``'s outputs plus ``loss``, ``ce_loss``, ``ctc_loss``,
            ``snr_loss`` (0 without an SNR head) and ``aux_ctc_loss`` (0 when
            the auxiliary landmark CTC is off).
        """
        out = self.encode(batch)
        tokens, token_lengths = batch["tokens"], batch["token_lengths"]
        device = out["memory"].device
        tokens, token_lengths = tokens.to(device), token_lengths.to(device)

        def ctc(logits: torch.Tensor) -> torch.Tensor:
            log_probs = logits.float().log_softmax(-1).transpose(0, 1)  # (T, B, V+1)
            return F.ctc_loss(log_probs, tokens[tokens >= 0], batch["lengths"].to(device), token_lengths,
                              blank=self.blank, zero_infinity=True)

        ctc_loss = ctc(out["ctc_logits"])
        aux_ctc_loss = torch.zeros((), device=device)
        if out["aux_ctc_logits"] is not None:
            aux_ctc_loss = ctc(out["aux_ctc_logits"])

        # Decoder: input <sos> y_1..y_L, target y_1..y_L <eos>.
        is_pad = tokens < 0
        sos = torch.full_like(tokens[:, :1], self.sos_eos)
        decoder_in = torch.cat([sos, tokens.masked_fill(is_pad, self.sos_eos)], dim=1)
        target = torch.cat([tokens.masked_fill(is_pad, -100), torch.full_like(sos, -100)], dim=1)
        target[torch.arange(len(tokens), device=device), token_lengths] = self.sos_eos
        decoder_logits = self.decode(decoder_in, out["memory"], out["mask"])
        ce_loss = F.cross_entropy(decoder_logits.float().flatten(0, 1), target.flatten(),
                                  ignore_index=-100, label_smoothing=self.label_smoothing)

        snr_loss = torch.zeros((), device=device)
        if out["snr_logits"] is not None:
            snr_loss = F.cross_entropy(out["snr_logits"].float(), batch["snr_class"].to(device))
        w_ce, w_ctc, w_snr = self.loss_weights
        loss = w_ce * ce_loss + w_ctc * ctc_loss + w_snr * snr_loss + self.aux_landmark_ctc * aux_ctc_loss
        out.update(loss=loss, ce_loss=ce_loss, ctc_loss=ctc_loss, snr_loss=snr_loss, aux_ctc_loss=aux_ctc_loss)
        return out

    def decode(self, decoder_in: torch.Tensor, memory: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        """Next-token logits ``(B, L, V+1)`` for decoder inputs ``(B, L)`` (causal)."""
        length = decoder_in.shape[1]
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=decoder_in.device), diagonal=1)
        hidden = self.decoder(self.positions(self.token_embedding(decoder_in)), memory, tgt_mask=causal,
                              tgt_key_padding_mask=None, memory_key_padding_mask=~memory_mask)
        return self.decoder_head(hidden)


def greedy_ctc_decode(ctc_logits: torch.Tensor, lengths: torch.Tensor, blank: int) -> List[List[int]]:
    """Best path per clip: argmax per frame, merge repeats, drop blanks."""
    best = ctc_logits.argmax(-1).cpu()
    hypotheses = []
    for path, length in zip(best, lengths.tolist()):
        ids, previous = [], None
        for token in path[:length].tolist():
            if token != previous and token != blank:
                ids.append(token)
            previous = token
        hypotheses.append(ids)
    return hypotheses
