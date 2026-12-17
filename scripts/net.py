from __future__ import annotations
import sys, os, csv, time, json, math, random, re, hashlib, base64, zlib, gc, copy
from collections import Counter
from pathlib import Path
from typing import *
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import sentencepiece as spm
PAD_IDX,SOS_IDX,EOS_IDX,UNK_IDX,SEP_IDX=range(5)
BEAM_WIDTH=4
LENGTH_PENALTY=0.6
CTC_MICROBATCH=32
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class CharVocab:
    def __init__(self, id_to_char: List[str]) -> None:
        self.id_to_char = list(id_to_char)
        self.char_to_id = {c: i for i, c in enumerate(self.id_to_char)}

    def __len__(self) -> int:
        return len(self.id_to_char)

    def encode(self, text: str) -> List[int]:
        ids = [self.char_to_id.get(ch, UNK_IDX) for ch in str(text)]
        return ids if ids else [UNK_IDX]

    def decode(self, ids: Sequence[int]) -> str:
        out = []
        for idx in ids:
            idx = int(idx)
            if idx == EOS_IDX:
                break
            if idx not in (PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX, SEP_IDX) and 0 <= idx < len(self.id_to_char):
                out.append(self.id_to_char[idx])
        return "".join(out).strip()

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> "CharVocab":
        return cls(json.loads(raw.decode("utf-8"))["id_to_char"])

def _load_spm_bytes(b: bytes):
    proc = spm.SentencePieceProcessor()
    proc.LoadFromSerializedProto(b)
    return proc

class UnifiedTextProcessor:
    def __init__(self, mode: str, src_tok: Any, tgt_tok: Any) -> None:
        self.mode = mode
        self.src_tok = src_tok
        self.tgt_tok = tgt_tok

    @property
    def src_vocab_size(self) -> int:
        return len(self.src_tok) if isinstance(self.src_tok, CharVocab) else int(self.src_tok.get_piece_size())

    @property
    def tgt_vocab_size(self) -> int:
        return len(self.tgt_tok) if isinstance(self.tgt_tok, CharVocab) else int(self.tgt_tok.get_piece_size())

    def encode_src_text(self, text: str, max_len: Optional[int] = None) -> List[int]:
        ids = self.src_tok.encode(text) if isinstance(self.src_tok, CharVocab) else list(self.src_tok.encode(text, out_type=int))
        if max_len is not None and len(ids) > max_len:
            ids = ids[:max_len]
        return ids if ids else [UNK_IDX]

    def encode_tgt_text(self, text: str, max_len: Optional[int] = None) -> List[int]:
        ids = self.tgt_tok.encode(text) if isinstance(self.tgt_tok, CharVocab) else list(self.tgt_tok.encode(text, out_type=int))
        if max_len is not None and len(ids) > max_len:
            ids = ids[:max_len]
        return [SOS_IDX] + (ids if ids else [UNK_IDX]) + [EOS_IDX]

    def decode_tgt_ids(self, ids: Sequence[int]) -> str:
        if isinstance(self.tgt_tok, CharVocab):
            return self.tgt_tok.decode(ids).strip()
        clean = []
        for idx in ids:
            idx = int(idx)
            if idx == EOS_IDX:
                break
            if idx not in (PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX):
                clean.append(idx)
        return self.tgt_tok.decode(clean).strip() if clean else ""

    @classmethod
    def from_checkpoint(cls, ckpt: Dict[str, Any]) -> "UnifiedTextProcessor":
        if "processor_mode" in ckpt and "src_tok_bytes" in ckpt:
            mode = str(ckpt["processor_mode"])
            sb, tb = bytes(ckpt["src_tok_bytes"]), bytes(ckpt["tgt_tok_bytes"])
            st = CharVocab.from_json_bytes(sb) if mode.startswith("char_") else _load_spm_bytes(sb)
            tt = CharVocab.from_json_bytes(tb) if mode.endswith("_char") else _load_spm_bytes(tb)
            return cls(mode, st, tt)
        sk = next(k for k in ("src_spm_model_bytes", "src_spm_bytes", "src_model_bytes") if k in ckpt)
        tk = next(k for k in ("tgt_spm_model_bytes", "tgt_spm_bytes", "tgt_model_bytes") if k in ckpt)
        return cls("bpe_to_bpe", _load_spm_bytes(bytes(ckpt[sk])), _load_spm_bytes(bytes(ckpt[tk])))

def _cast_amp(x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and torch.is_autocast_enabled():
        dt = torch.get_autocast_dtype("cuda") if hasattr(torch, "get_autocast_dtype") else torch.get_autocast_gpu_dtype()
        if x.dtype != dt:
            return x.to(dtype=dt)
    return x

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("pe", self._build_pe(max_len, d_model), persistent=False)

    @staticmethod
    def _build_pe(length: int, d_model: int, device=None) -> torch.Tensor:
        pe = torch.zeros(length, d_model, dtype=torch.float32, device=device)
        pos = torch.arange(0, length, dtype=torch.float32, device=device).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        end_pos = start_pos + x.size(1)
        if end_pos > self.pe.size(1):
            self.pe = self._build_pe(max(end_pos + 256, self.pe.size(1) * 2), self.d_model, device=x.device)
        return self.dropout(x + self.pe[:, start_pos:end_pos, :].to(dtype=x.dtype))

class SDPAMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 512, nhead: int = 8, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model, self.nhead, self.head_dim, self.dropout_p = d_model, nhead, d_model // nhead, dropout
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), x.size(1), self.nhead, self.head_dim).transpose(1, 2).contiguous()

    def project_kv(self, memory: torch.Tensor):
        return self._shape(self.k_proj(memory)), self._shape(self.v_proj(memory))

    def forward(self, x, attn_mask=None, key_padding_mask=None, is_causal: bool = False):
        if attn_mask is None and key_padding_mask is not None:
            attn_mask = (~key_padding_mask)[:, None, None, :]
        return self.forward_self(x, attn_mask=attn_mask, is_causal=is_causal)

    def forward_self(self, x, attn_mask=None, is_causal: bool = False):
        q, k, v = self._shape(self.q_proj(x)), self._shape(self.k_proj(x)), self._shape(self.v_proj(x))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal)
        return self.out_proj(out.transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.d_model))

    def forward_self_step(self, x_step, past_kv=None):
        q, kn, vn = self._shape(self.q_proj(x_step)), self._shape(self.k_proj(x_step)), self._shape(self.v_proj(x_step))
        k, v = (torch.cat([past_kv[0], kn], dim=2), torch.cat([past_kv[1], vn], dim=2)) if past_kv is not None else (kn, vn)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        return self.out_proj(out.transpose(1, 2).contiguous().view(x_step.size(0), 1, self.d_model)), (k, v)

    def forward_cross(self, x, k_cross, v_cross, src_attn_mask=None):
        q = self._shape(self.q_proj(x))
        if k_cross.dtype != q.dtype:
            k_cross, v_cross = k_cross.to(q.dtype), v_cross.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k_cross, v_cross, attn_mask=src_attn_mask, dropout_p=0.0, is_causal=False)
        return self.out_proj(out.transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.d_model))

class ConformerFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_ff), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)

class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.15) -> None:
        super().__init__()
        self.pre_norm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model)
        self.conv_norm = nn.LayerNorm(d_model)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_pad_mask=None):
        x = self.pre_norm(x)
        p1 = src_pad_mask.unsqueeze(-1) if src_pad_mask is not None else None
        p2 = src_pad_mask.unsqueeze(1) if src_pad_mask is not None else None
        if p1 is not None: x = x.masked_fill(p1, 0.0)
        x = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        if p2 is not None: x = x.masked_fill(p2, 0.0)
        x = self.activation(self.conv_norm(self.depthwise_conv(x).transpose(1, 2))).transpose(1, 2)
        x = self.dropout(self.pointwise_conv2(x).transpose(1, 2))
        if p1 is not None: x = x.masked_fill(p1, 0.0)
        return x

class ConformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.ffn1 = ConformerFeedForward(d_model, d_ff, dropout)
        self.norm_attn = nn.LayerNorm(d_model)
        self.self_attn = SDPAMultiHeadAttention(d_model, nhead, dropout)
        self.drop_attn = nn.Dropout(dropout)
        self.conv_module = ConformerConvModule(d_model, kernel_size, dropout)
        self.ffn2 = ConformerFeedForward(d_model, d_ff, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, src_pad_mask=None, src_attn_mask=None):
        x = x + 0.5 * self.ffn1(x)
        x = x + self.drop_attn(self.self_attn(self.norm_attn(x), attn_mask=src_attn_mask, key_padding_mask=src_pad_mask))
        x = x + self.conv_module(x, src_pad_mask=src_pad_mask)
        x = x + 0.5 * self.ffn2(x)
        x = self.final_norm(x)
        if src_pad_mask is not None: x = x.masked_fill(src_pad_mask.unsqueeze(-1), 0.0)
        return x

class ConformerEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, nhead: int, num_layers: int, dim_feedforward: int, conv_kernel_size: int, dropout: float = 0.15, max_pos_len: int = 1024) -> None:
        super().__init__()
        self.d_model = d_model
        self.embed_scale = math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_pos_len, dropout=dropout)
        self.layers = nn.ModuleList([ConformerEncoderLayer(d_model, nhead, dim_feedforward, conv_kernel_size, dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, src, src_pad_mask=None, src_attn_mask=None):
        if src_pad_mask is None: src_pad_mask = src.eq(PAD_IDX)
        if src_attn_mask is None: src_attn_mask = (~src_pad_mask)[:, None, None, :]
        x = _cast_amp(self.pos_enc(self.embedding(src) * self.embed_scale, 0)).masked_fill(src_pad_mask.unsqueeze(-1), 0.0)
        for layer in self.layers:
            x = layer(x, src_pad_mask=src_pad_mask, src_attn_mask=src_attn_mask)
        return _cast_amp(self.final_norm(x).masked_fill(src_pad_mask.unsqueeze(-1), 0.0))

class PreLNDecoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = SDPAMultiHeadAttention(d_model, nhead, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = SDPAMultiHeadAttention(d_model, nhead, dropout)
        self.drop2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model))
        self.drop3 = nn.Dropout(dropout)

    def forward(self, x, kc, vc, src_attn_mask):
        x = x + self.drop1(self.self_attn.forward_self(self.norm1(x), is_causal=True))
        x = x + self.drop2(self.cross_attn.forward_cross(self.norm2(x), kc, vc, src_attn_mask=src_attn_mask))
        return x + self.drop3(self.ffn(self.norm3(x)))

    def forward_step(self, x_step, past_kv, kc, vc, src_attn_mask):
        so, nkv = self.self_attn.forward_self_step(self.norm1(x_step), past_kv=past_kv)
        x_step = x_step + self.drop1(so)
        x_step = x_step + self.drop2(self.cross_attn.forward_cross(self.norm2(x_step), kc, vc, src_attn_mask=src_attn_mask))
        return x_step + self.drop3(self.ffn(self.norm3(x_step))), nkv

class PreLNTransformerDecoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, nhead: int, num_layers: int, dim_feedforward: int, dropout: float = 0.15, max_pos_len: int = 1024) -> None:
        super().__init__()
        self.vocab_size, self.d_model, self.embed_scale = vocab_size, d_model, math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_pos_len, dropout=dropout)
        self.layers = nn.ModuleList([PreLNDecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def precompute_cross_kv(self, memory):
        return [layer.cross_attn.project_kv(memory) for layer in self.layers]

    def forward(self, tgt_in, cross_kv_cache, src_attn_mask):
        x = _cast_amp(self.pos_enc(self.embedding(tgt_in) * self.embed_scale, 0))
        for layer, (kc, vc) in zip(self.layers, cross_kv_cache):
            x = layer(x, kc, vc, src_attn_mask)
        return _cast_amp(self.final_norm(x))

    def forward_step(self, next_tok, step_idx, past_kv, cross_kv, src_attn_mask):
        x = _cast_amp(self.pos_enc(self.embedding(next_tok.unsqueeze(1)) * self.embed_scale, step_idx))
        new_kv = []
        for layer, pkv, (kc, vc) in zip(self.layers, past_kv, cross_kv):
            x, ukv = layer.forward_step(x, pkv, kc, vc, src_attn_mask)
            new_kv.append(ukv)
        return _cast_amp(self.final_norm(x)).squeeze(1), new_kv

class Seq2SeqConformerV4(nn.Module):
    def __init__(self, encoder: ConformerEncoder, decoder: PreLNTransformerDecoder, use_ctc: bool = False, ctc_upsample: int = 1) -> None:
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.use_ctc, self.ctc_upsample = bool(use_ctc), max(1, int(ctc_upsample))
        if self.use_ctc:
            d = encoder.d_model
            self.ctc_up = nn.Linear(d, d * self.ctc_upsample) if self.ctc_upsample > 1 else None
            self.ctc_proj = nn.Linear(d, decoder.vocab_size)
        else:
            self.ctc_up = self.ctc_proj = None

    def encode(self, src):
        pad_m = src.eq(PAD_IDX)
        val_m = ~pad_m
        mem = self.encoder(src, src_pad_mask=pad_m, src_attn_mask=val_m[:, None, None, :])
        return mem, val_m, self.decoder.precompute_cross_kv(mem)

    def compute_ctc_logits(self, mem):
        if self.ctc_upsample > 1 and self.ctc_up is not None:
            b, s, d = mem.shape
            return self.ctc_proj(F.gelu(self.ctc_up(mem)).view(b, s * self.ctc_upsample, d))
        return self.ctc_proj(mem)

    @torch.inference_mode()
    def beam_search_nbest(self, src, src_lengths, beam_width=BEAM_WIDTH, length_penalty=LENGTH_PENALTY, max_len=224, len_ratio_cap=1.5, score_ctc_gpu=True):
        bsz, vocab_size = src.size(0), self.decoder.vocab_size
        k = min(beam_width, max(1, vocab_size - 4))
        device = src.device
        mem, src_vm, cross_kv = self.encode(src)
        src_mk = src_vm.repeat_interleave(k, dim=0)[:, None, None, :]
        cross_kv_k = [(kc.repeat_interleave(k, dim=0), vc.repeat_interleave(k, dim=0)) for kc, vc in cross_kv]
        past_kv_k = [None] * len(self.decoder.layers)

        beam_scores = torch.full((bsz, k), float("-inf"), device=device, dtype=torch.float32)
        beam_scores[:, 0] = 0.0
        seqs = torch.full((bsz * k, 1), SOS_IDX, dtype=torch.long, device=device)
        finished = torch.zeros((bsz, k), dtype=torch.bool, device=device)
        lengths = torch.zeros((bsz, k), dtype=torch.long, device=device)
        dyn_cap = max(1, min(int(src.size(1) * len_ratio_cap) + 20, max_len))
        batch_base = torch.arange(bsz, device=device).unsqueeze(1) * k

        for step in range(dyn_cap):
            dec_v, next_kv_k = self.decoder.forward_step(seqs[:, -1], step, past_kv_k, cross_kv_k, src_mk)
            logits = self.decoder.fc_out(dec_v).float()
            logits[:, PAD_IDX] = logits[:, SOS_IDX] = logits[:, UNK_IDX] = float("-inf")
            if step == 0:
                logits[:, EOS_IDX] = float("-inf")
            lp_step = F.log_softmax(logits, dim=-1).view(bsz, k, vocab_size)
            lp_step = lp_step.masked_fill(finished.unsqueeze(-1), float("-inf"))
            lp_step[:, :, PAD_IDX] = torch.where(finished, torch.zeros_like(beam_scores), lp_step[:, :, PAD_IDX])

            cand_raw = beam_scores.unsqueeze(-1) + lp_step
            cand_lens = lengths.unsqueeze(-1) + (~finished).unsqueeze(-1).long()
            cand_norm = cand_raw / (((5.0 + cand_lens.float()) / 6.0) ** length_penalty)
            _, top_idx = cand_norm.view(bsz, k * vocab_size).topk(k, dim=-1)
            parent_b, next_tok = top_idx // vocab_size, top_idx % vocab_size

            beam_scores = cand_raw.view(bsz, k * vocab_size).gather(1, top_idx)
            prev_fin = finished.gather(1, parent_b)
            lengths = lengths.gather(1, parent_b) + (~prev_fin).long()
            finished = prev_fin | (next_tok == EOS_IDX)

            flat_idx = (batch_base + parent_b).view(-1)
            seqs = torch.cat([seqs.index_select(0, flat_idx), next_tok.view(bsz * k, 1)], dim=1)
            past_kv_k = [(kt.index_select(0, flat_idx), vt.index_select(0, flat_idx)) for kt, vt in next_kv_k]
            if (step + 1) % 4 == 0 and bool(finished.all()):
                break

        normalized = beam_scores / (((5.0 + lengths.float()) / 6.0) ** length_penalty)
        order = normalized.argsort(dim=-1, descending=True, stable=True)
        out_seqs = seqs.index_select(0, (batch_base + order).reshape(-1))[:, 1:].reshape(bsz, k, -1).cpu().tolist()
        out_scores = normalized.gather(1, order).cpu().tolist()
        ctc_scores = [[float("nan")] * k for _ in range(bsz)]

        if score_ctc_gpu and self.use_ctc and self.ctc_proj is not None:
            ctc_lp = F.log_softmax(self.compute_ctc_logits(mem).float(), dim=-1)
            in_lens_cpu = ((src_lengths.to(device) if src_lengths is not None else src_vm.sum(dim=1)) * self.ctc_upsample).long().cpu().tolist()
            valid_jobs = []
            for bi in range(bsz):
                avail = int(in_lens_cpu[bi])
                for ki in range(k):
                    content = []
                    for tok in out_seqs[bi][ki]:
                        if tok == EOS_IDX: break
                        if tok not in (PAD_IDX, SOS_IDX, UNK_IDX): content.append(int(tok))
                    tl = len(content)
                    if tl > 0 and avail >= tl + sum(1 for a, b in zip(content[:-1], content[1:]) if a == b):
                        valid_jobs.append((bi, ki, content, avail))
            for sj in range(0, len(valid_jobs), CTC_MICROBATCH):
                cj = valid_jobs[sj : sj + CTC_MICROBATCH]
                bsel = torch.tensor([j[0] for j in cj], dtype=torch.long, device=device)
                lp_sub = ctc_lp.index_select(0, bsel).transpose(0, 1).contiguous()
                losses = F.ctc_loss(
                    lp_sub,
                    torch.tensor([t for j in cj for t in j[2]], dtype=torch.long),
                    torch.tensor([j[3] for j in cj], dtype=torch.long),
                    torch.tensor([len(j[2]) for j in cj], dtype=torch.long),
                    blank=PAD_IDX, reduction="none", zero_infinity=False,
                ).detach().cpu().tolist()
                for (bi, ki, content, _), lv in zip(cj, losses):
                    if math.isfinite(lv):
                        ctc_scores[bi][ki] = -float(lv) / float(len(content))

        return [[(out_seqs[bi][ki], float(out_scores[bi][ki]), float(ctc_scores[bi][ki])) for ki in range(k)] for bi in range(bsz)]

def load_conformer_ckpt(pt_path: str) -> Tuple[Seq2SeqConformerV4, UnifiedTextProcessor, Dict[str, Any]]:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    raw_sd = ckpt.get("model_state_dict") or ckpt.get("state_dict")
    sd = {}
    for k, v in raw_sd.items():
        ck = k[10:] if k.startswith("_orig_mod.") else (k[7:] if k.startswith("module.") else k)
        if not ck.endswith(".pos_enc.pe"):
            sd[ck] = v
    proc = UnifiedTextProcessor.from_checkpoint(ckpt)
    src_v, d_m = sd["encoder.embedding.weight"].shape
    tgt_v, _ = sd["decoder.embedding.weight"].shape
    enc_l = len({int(k.split(".")[2]) for k in sd if k.startswith("encoder.layers.")})
    dec_l = len({int(k.split(".")[2]) for k in sd if k.startswith("decoder.layers.")})
    d_ff = int(sd["encoder.layers.0.ffn1.net.1.weight"].shape[0])
    conv_k = int(sd["encoder.layers.0.conv_module.depthwise_conv.weight"].shape[2])
    use_ctc = ("ctc_proj.weight" in sd)
    ctc_up = (int(sd["ctc_up.weight"].shape[0]) // int(d_m)) if ("ctc_up.weight" in sd) else 1
    hp_raw = ckpt.get("hyperparams", {}) or {}
    nh = int(hp_raw.get("nhead", 8 if d_m % 8 == 0 else (6 if d_m % 6 == 0 else 4)))
    max_src = int(hp_raw.get("max_src_len", hp_raw.get("max_train_seq_len", 440 if proc.mode.startswith("char_") else 192)))
    max_dec = int(hp_raw.get("max_decode_len", 244 if proc.mode.startswith("char_") else 224))
    enc = ConformerEncoder(src_v, int(d_m), nh, enc_l, d_ff, conv_k)
    dec = PreLNTransformerDecoder(tgt_v, int(d_m), nh, dec_l, d_ff)
    model = Seq2SeqConformerV4(enc, dec, use_ctc=use_ctc, ctc_upsample=ctc_up)
    model.load_state_dict(sd, strict=True)
    return model.to(DEVICE).eval(), proc, {"max_src_len": max_src, "max_decode_len": max_dec, "use_ctc": use_ctc, "mode": proc.mode}
