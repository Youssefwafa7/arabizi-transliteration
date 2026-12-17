"""
Self-contained inference engine for Egyptian Arabizi -> Egyptian Arabic transliteration.
Supports:
  - CaseDoc214 Conformer checkpoints (v27_full100_p7.pt, v24_polish_p7.pt, v20_longctx_p7.pt, v15_casedoc.pt)
  - Plain Seq2SeqConformerV4 checkpoints (best_conformer_v3_bpe6k.pt, best_E1_phase2.pt, best_E2_clean_phase2.pt)
  - Optional Phase-2 Egyptian Causal LM (best_egyptian_causal_lm_phase2.pt, PPL 49.39) beam reranking
  - Post-processing: Eastern-Arabic digits (0-9 -> ٠-٩), Arabic percent (% -> ٪), punctuation cleanup

100% trained from scratch on competition data (zero external data / zero pretrained weights).
"""
from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX, SEP_IDX = range(5)

ZERO_WIDTH_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\u061c\u00ad\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)
REPEAT4_RE = re.compile(r"([^\n])\1{3,}")
HORIZ_WS_RE = re.compile(r"[ \t\xa0\u1680\u2000-\u200a\u202f\u205f\u3000]+")
INDIC_TRANS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
STANDALONE_DIG_RE = re.compile(r"(?<![A-Za-z])[0-9]+(?![A-Za-z])")
STOP_RE = re.compile(r"(?<=[.?!؟])\s+")
FENCE_RE = re.compile(r"(?<=[.,?!:;،؟؛])\s+")

COMMON_WORDS = (
    "w we el al wel bel fel b l bl ll fe fi fy fl mn men min en enn 3shan 3ashan "
    "3ala 3la 3al ana nahar nhar abyad eh eih e7na a7na kda keda da dah de di "
    "ya3ni ya3ny y3ny elly ally eli mawdoo3 elnaharda aktr aktar awy awe awi gdn "
    "gedan gdan aw how howa hwa hya heya bs bas mesh msh momken mmkn kan nas 7aga "
    "rabena kol kl kman kaman ya 3n 3an 7ad kont knt - masr m3 ma3 awel 3ayz 3ayez "
    "bet2ol ba3d fyh feh wala wla zay zy lakon laken la2en gheir 3'eer 2al qal hatha "
    "haza hazihi allati allazi yumkin qad hayth 7ayth lazem bardo brdo lesa lssa "
    "tab3an 5ososan khososan"
).split()

BIGRAMS = [
    "aa", "ee", "oo", "gh", "kh", "th", "sh", "3'", "7'", "el-", "w-", " el",
    " el ", " be", " bet", "ya ", "ah ", "eh ", "iya", "eya", "2a", " b", " mn",
    "2e", "6", "5", "8", "9", "q", "p", "v", " - ",
]


def clean_fr_text(raw: str) -> str:
    s = unicodedata.normalize("NFC", str(raw).replace("\r\n", "\n").replace("\r", "\n"))
    s = ZERO_WIDTH_RE.sub("", s)
    s = REPEAT4_RE.sub(r"\1\1\1", s)
    s = HORIZ_WS_RE.sub(" ", s)
    lines = [ln.strip() for ln in s.split("\n") if ln.strip()]
    return " ".join(lines) if lines else ""


def postprocess_arabic(text: str, use_indic: bool = True) -> str:
    s = HORIZ_WS_RE.sub(" ", text).strip()
    s = s.replace("…", "...")
    if use_indic:
        if any("0" <= ch <= "9" for ch in s):
            s = STANDALONE_DIG_RE.sub(lambda m: m.group(0).translate(INDIC_TRANS), s)
        s = s.replace("%", "٪")
    return s


def doc_signature(s: str) -> np.ndarray:
    x = s.lower()
    ws = x.split()
    n = max(1, len(ws))
    c = Counter(ws)
    raw_ws = s.split()
    rn = max(1, len(raw_ws))
    vals = [
        min(3.0, len(x) / 1600.0),
        len(c) / n,
        len(x) / n / 7.0,
        sum(w[0].isupper() for w in raw_ws) / rn * 6.0,
        sum(w.isupper() and len(w) > 1 for w in raw_ws) / rn * 10.0,
        float(s.islower()),
        float(s[:1].isupper()),
        float(" - " in x),
        float("-" in x.replace(" - ", " ")),
        float("!" in x),
        float("?" in x),
        float('"' in x),
        float("," in x),
        float(":" in x),
        float(";" in x),
        float("(" in x),
    ]
    cc = Counter(x)
    vals += [min(2.0, cc[ch] / n * 6.0) for ch in "abcdefghijklmnopqrstuvwxyz0123456789'-!?.,:;()"]
    vals += [min(2.0, c[w] * 30.0 / n) for w in COMMON_WORDS]
    vals += [min(2.0, x.count(p) / n * 12.0) for p in BIGRAMS]
    return np.asarray(vals, dtype=np.float32)


SIG_DIM = len(doc_signature("test"))


def split_chunks(text: str, char_limit: int = 650) -> List[str]:
    if len(text) <= char_limit:
        return [text]
    units = STOP_RE.split(text)
    chunks: List[str] = []
    buf: List[str] = []
    cur = 0
    for u in units:
        u = u.strip()
        if not u:
            continue
        if len(u) > char_limit:
            if buf:
                chunks.append(" ".join(buf))
                buf, cur = [], 0
            for sub in FENCE_RE.split(u):
                sub = sub.strip()
                if not sub:
                    continue
                if cur + len(sub) + 1 > char_limit and buf:
                    chunks.append(" ".join(buf))
                    buf, cur = [sub], len(sub)
                else:
                    buf.append(sub)
                    cur += len(sub) + 1
        elif cur + len(u) + 1 > char_limit and buf:
            chunks.append(" ".join(buf))
            buf, cur = [u], len(u)
        else:
            buf.append(u)
            cur += len(u) + 1
    if buf:
        chunks.append(" ".join(buf))
    return chunks or [text]


class CharVocab:
    def __init__(self, id_to_char: Sequence[str]) -> None:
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


def build_piece_table(proc: UnifiedTextProcessor) -> List[str]:
    if isinstance(proc.src_tok, CharVocab):
        return list(proc.src_tok.id_to_char)
    return [proc.src_tok.id_to_piece(i).replace("\u2581", " ") for i in range(proc.src_vocab_size)]


def encode_case_ids(s: str, proc: UnifiedTextProcessor, piece_table: List[str]) -> List[int]:
    s_low = s.lower()
    ids = proc.encode_src_text(s_low)
    if s == s_low or len(s_low) != len(s):
        return ids
    vsize = len(piece_table)
    out = []
    cur = 0
    n = len(s_low)
    for tid in ids:
        p = piece_table[tid].lstrip(" ")
        tag = 0
        if p and cur < n:
            idx = s_low.find(p, cur, min(n, cur + len(p) + 6))
            if idx != -1:
                orig = s[idx : idx + len(p)]
                if orig and orig != p:
                    if orig.isupper() and len(orig) > 1:
                        tag = 2
                    elif orig[0].isupper() and (len(orig) == 1 or orig[1:].islower()):
                        tag = 1
                    else:
                        tag = 3
                cur = idx + len(p)
        out.append(tid + tag * vsize)
    return out


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.0) -> None:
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
    def __init__(self, d_model: int = 512, nhead: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model, self.nhead, self.head_dim = d_model, nhead, d_model // nhead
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
        out = F.scaled_dot_product_attention(q, k_cross, v_cross, attn_mask=src_attn_mask, dropout_p=0.0, is_causal=False)
        return self.out_proj(out.transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.d_model))


class ConformerFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_ff), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.0) -> None:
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
        if p1 is not None:
            x = x.masked_fill(p1, 0.0)
        x = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        if p2 is not None:
            x = x.masked_fill(p2, 0.0)
        x = self.activation(self.conv_norm(self.depthwise_conv(x).transpose(1, 2))).transpose(1, 2)
        x = self.dropout(self.pointwise_conv2(x).transpose(1, 2))
        if p1 is not None:
            x = x.masked_fill(p1, 0.0)
        return x


class ConformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, kernel_size: int) -> None:
        super().__init__()
        self.ffn1 = ConformerFeedForward(d_model, d_ff)
        self.norm_attn = nn.LayerNorm(d_model)
        self.self_attn = SDPAMultiHeadAttention(d_model, nhead)
        self.drop_attn = nn.Dropout(0.0)
        self.conv_module = ConformerConvModule(d_model, kernel_size)
        self.ffn2 = ConformerFeedForward(d_model, d_ff)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, src_pad_mask=None, src_attn_mask=None):
        x = x + 0.5 * self.ffn1(x)
        x = x + self.drop_attn(self.self_attn(self.norm_attn(x), attn_mask=src_attn_mask, key_padding_mask=src_pad_mask))
        x = x + self.conv_module(x, src_pad_mask=src_pad_mask)
        x = x + 0.5 * self.ffn2(x)
        x = self.final_norm(x)
        if src_pad_mask is not None:
            x = x.masked_fill(src_pad_mask.unsqueeze(-1), 0.0)
        return x


class CaseDocEmbedding(nn.Module):
    def __init__(self, base_emb: nn.Embedding, sig_dim: int = SIG_DIM) -> None:
        super().__init__()
        self.lexical = base_emb
        self.size = base_emb.num_embeddings
        dim = base_emb.embedding_dim
        self.case = nn.Embedding(4, dim, padding_idx=0)
        self.doc = nn.Sequential(
            nn.Linear(sig_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.0),
            nn.Linear(192, dim),
        )
        self.current_doc: Optional[torch.Tensor] = None

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        tok = src % self.size
        ctag = src // self.size
        out = self.lexical(tok) + self.case(ctag)
        if self.current_doc is not None:
            out = out + 0.10 * self.doc(self.current_doc).unsqueeze(1)
        return out


class ConformerEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, nhead: int, num_layers: int, dim_feedforward: int, conv_kernel_size: int, sig_dim: int = 0) -> None:
        super().__init__()
        self.d_model = d_model
        self.embed_scale = math.sqrt(d_model)
        base_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.embedding: nn.Module = CaseDocEmbedding(base_emb, sig_dim) if sig_dim > 0 else base_emb
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=1024)
        self.layers = nn.ModuleList([ConformerEncoderLayer(d_model, nhead, dim_feedforward, conv_kernel_size) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, src, src_pad_mask=None, src_attn_mask=None):
        if src_pad_mask is None:
            src_pad_mask = src.eq(PAD_IDX)
        if src_attn_mask is None:
            src_attn_mask = (~src_pad_mask)[:, None, None, :]
        x = self.pos_enc(self.embedding(src) * self.embed_scale, 0).masked_fill(src_pad_mask.unsqueeze(-1), 0.0)
        for layer in self.layers:
            x = layer(x, src_pad_mask=src_pad_mask, src_attn_mask=src_attn_mask)
        return self.final_norm(x).masked_fill(src_pad_mask.unsqueeze(-1), 0.0)


class PreLNDecoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = SDPAMultiHeadAttention(d_model, nhead)
        self.drop1 = nn.Dropout(0.0)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = SDPAMultiHeadAttention(d_model, nhead)
        self.drop2 = nn.Dropout(0.0)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(0.0), nn.Linear(dim_feedforward, d_model))
        self.drop3 = nn.Dropout(0.0)

    def forward_step(self, x_step, past_kv, kc, vc, src_attn_mask):
        so, nkv = self.self_attn.forward_self_step(self.norm1(x_step), past_kv=past_kv)
        x_step = x_step + self.drop1(so)
        x_step = x_step + self.drop2(self.cross_attn.forward_cross(self.norm2(x_step), kc, vc, src_attn_mask=src_attn_mask))
        return x_step + self.drop3(self.ffn(self.norm3(x_step))), nkv


class PreLNTransformerDecoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, nhead: int, num_layers: int, dim_feedforward: int) -> None:
        super().__init__()
        self.vocab_size, self.d_model, self.embed_scale = vocab_size, d_model, math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=1024)
        self.layers = nn.ModuleList([PreLNDecoderLayer(d_model, nhead, dim_feedforward) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def precompute_cross_kv(self, memory):
        return [layer.cross_attn.project_kv(memory) for layer in self.layers]

    def forward_step(self, next_tok, step_idx, past_kv, cross_kv, src_attn_mask):
        x = self.pos_enc(self.embedding(next_tok.unsqueeze(1)) * self.embed_scale, step_idx)
        new_kv = []
        for layer, pkv, (kc, vc) in zip(self.layers, past_kv, cross_kv):
            x, ukv = layer.forward_step(x, pkv, kc, vc, src_attn_mask)
            new_kv.append(ukv)
        return self.final_norm(x).squeeze(1), new_kv


class Seq2SeqConformer(nn.Module):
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

    @torch.inference_mode()
    def beam_search(self, src: torch.Tensor, beam_width: int = 4, length_penalty: float = 0.6, max_len: int = 320) -> List[Tuple[List[int], float]]:
        bsz, vocab_size = src.size(0), self.decoder.vocab_size
        k = max(1, min(beam_width, vocab_size - 4))
        device = src.device
        pad_m = src.eq(PAD_IDX)
        val_m = ~pad_m
        mem = self.encoder(src, src_pad_mask=pad_m, src_attn_mask=val_m[:, None, None, :])
        cross_kv = self.decoder.precompute_cross_kv(mem)
        src_mk = val_m.repeat_interleave(k, dim=0)[:, None, None, :]
        cross_kv_k = [(kc.repeat_interleave(k, dim=0), vc.repeat_interleave(k, dim=0)) for kc, vc in cross_kv]
        past_kv_k = [None] * len(self.decoder.layers)

        beam_scores = torch.full((bsz, k), float("-inf"), device=device)
        beam_scores[:, 0] = 0.0
        seqs = torch.full((bsz * k, 1), SOS_IDX, dtype=torch.long, device=device)
        finished = torch.zeros((bsz, k), dtype=torch.bool, device=device)
        lengths = torch.zeros((bsz, k), dtype=torch.long, device=device)
        dyn_cap = max(8, min(int(src.size(1) * 1.65) + 24, max_len))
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
            if bool(finished.all()):
                break

        normalized = beam_scores / (((5.0 + lengths.float()) / 6.0) ** length_penalty)
        order = normalized.argsort(dim=-1, descending=True, stable=True)
        out_seqs = seqs.index_select(0, (batch_base + order).reshape(-1))[:, 1:].reshape(bsz, k, -1).cpu().tolist()
        out_scores = normalized.gather(1, order).cpu().tolist()
        return [(out_seqs[0][ki], float(out_scores[0][ki])) for ki in range(k)]


class CausalLMBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = SDPAMultiHeadAttention(d_model, nhead)
        self.drop1 = nn.Dropout(0.0)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(0.0), nn.Linear(d_ff, d_model))
        self.drop2 = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.self_attn(self.norm1(x), is_causal=True))
        return x + self.drop2(self.ffn(self.norm2(x)))


class EgyptianCausalLMv5(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, nhead: int, num_layers: int, d_ff: int, max_len: int = 1024) -> None:
        super().__init__()
        self.embed_scale = math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.layers = nn.ModuleList([CausalLMBlock(d_model, nhead, d_ff) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, vocab_size)

    @torch.inference_mode()
    def score_nll(self, token_ids: List[int], history_ids: Optional[List[int]] = None, device: torch.device = torch.device("cpu")) -> float:
        hist = list(history_ids or [])[-360:]
        full = [SOS_IDX] + hist + token_ids + [EOS_IDX]
        if len(full) < 2:
            return 0.0
        inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
        x = self.pos_enc(self.embedding(inp) * self.embed_scale, 0)
        for layer in self.layers:
            x = layer(x)
        logits = self.fc_out(self.final_norm(x))
        lp = F.log_softmax(logits, dim=-1)
        tok_lp = lp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)[0]
        start = len(hist)
        return float(-tok_lp[start:].sum().item())


def find_default_checkpoint() -> Path:
    search_dirs = [
        Path(__file__).resolve().parents[1] / "models",
        _REPO_ROOT / "local" / "checkpoints",
    ]
    names = [
        "v27_full100_p7.pt",
        "v24_polish_p7.pt",
        "v20_longctx_p7.pt",
        "v15_casedoc.pt",
        "best_conformer_v3_bpe6k.pt",
    ]
    for d in search_dirs:
        for n in names:
            p = d / n
            if p.exists():
                return p
    raise FileNotFoundError(f"No model checkpoint found in {search_dirs}")


def find_default_lm() -> Optional[Path]:
    for d in (Path(__file__).resolve().parents[1] / "models", _REPO_ROOT / "local" / "checkpoints"):
        p = d / "best_egyptian_causal_lm_phase2.pt"
        if p.exists():
            return p
    return None


class ArabiziTransliterator:
    def __init__(
        self,
        model_path: Optional[str] = None,
        lm_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model_path = Path(model_path) if model_path else find_default_checkpoint()
        t0 = time.perf_counter()
        ckpt = torch.load(str(self.model_path), map_location="cpu", weights_only=True)
        raw_sd = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt.get("state")
        sd = {}
        for k, v in raw_sd.items():
            ck = k[10:] if k.startswith("_orig_mod.") else (k[7:] if k.startswith("module.") else k)
            if not ck.endswith(".pos_enc.pe"):
                sd[ck] = v
        self.proc = UnifiedTextProcessor.from_checkpoint(ckpt)
        self.piece_table = build_piece_table(self.proc)
        self.has_casedoc = "encoder.embedding.lexical.weight" in sd
        if self.has_casedoc:
            src_v, d_m = sd["encoder.embedding.lexical.weight"].shape
            sig_dim = int(sd["encoder.embedding.doc.0.weight"].shape[1])
        else:
            src_v, d_m = sd["encoder.embedding.weight"].shape
            sig_dim = 0
        tgt_v, _ = sd["decoder.embedding.weight"].shape
        enc_l = len({int(k.split(".")[2]) for k in sd if k.startswith("encoder.layers.")})
        dec_l = len({int(k.split(".")[2]) for k in sd if k.startswith("decoder.layers.")})
        d_ff = int(sd["encoder.layers.0.ffn1.net.1.weight"].shape[0])
        conv_k = int(sd["encoder.layers.0.conv_module.depthwise_conv.weight"].shape[2])
        use_ctc = "ctc_proj.weight" in sd
        ctc_up = (int(sd["ctc_up.weight"].shape[0]) // int(d_m)) if "ctc_up.weight" in sd else 1
        hp = ckpt.get("hyperparams", {}) or {}
        nhead = int(hp.get("nhead", 8 if d_m % 8 == 0 else 4))

        enc = ConformerEncoder(src_v, int(d_m), nhead, enc_l, d_ff, conv_k, sig_dim=sig_dim)
        dec = PreLNTransformerDecoder(tgt_v, int(d_m), nhead, dec_l, d_ff)
        self.model = Seq2SeqConformer(enc, dec, use_ctc=use_ctc, ctc_upsample=ctc_up)
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device).eval()

        self.params_m = sum(p.numel() for p in self.model.parameters()) / 1e6
        self.arch_name = str(ckpt.get("architecture", self.model_path.stem))
        self.load_ms = (time.perf_counter() - t0) * 1000.0

        # Optional Phase-2 Egyptian Causal LM (PPL 49.39) for paragraph-aware beam reranking
        self.lm_model: Optional[EgyptianCausalLMv5] = None
        self.lm_tok = None
        self.lm_path = Path(lm_path) if lm_path else find_default_lm()
        if self.lm_path and self.lm_path.exists():
            try:
                lck = torch.load(str(self.lm_path), map_location="cpu", weights_only=True)
                lsd = {
                    (k[10:] if k.startswith("_orig_mod.") else (k[7:] if k.startswith("module.") else k)): v
                    for k, v in (lck.get("model_state_dict") or lck.get("state_dict")).items()
                    if not k.endswith(".pos_enc.pe")
                }
                lv, ld = lsd["embedding.weight"].shape
                ll = len({int(k.split(".")[1]) for k in lsd if k.startswith("layers.")})
                ldff = int(lsd["layers.0.ffn.0.weight"].shape[0])
                lhp = lck.get("hyperparams", {}) or {}
                lnh = int(lhp.get("nhead", 8 if ld % 8 == 0 else 4))
                self.lm_model = EgyptianCausalLMv5(lv, int(ld), lnh, ll, ldff, max_len=int(lhp.get("max_len", 1024)))
                self.lm_model.load_state_dict(lsd, strict=True)
                self.lm_model.to(self.device).eval()
                tk = next(k for k in ("tgt_tok_bytes", "spm_model_bytes", "tgt_spm_model_bytes", "tok_bytes") if k in lck)
                self.lm_tok = _load_spm_bytes(bytes(lck[tk]))
            except Exception:
                self.lm_model = None
                self.lm_tok = None

    def info(self) -> Dict[str, Any]:
        return {
            "model_file": self.model_path.name,
            "architecture": self.arch_name,
            "params_m": round(self.params_m, 2),
            "casedoc_conditioning": self.has_casedoc,
            "device": str(self.device),
            "lm_reranker_loaded": self.lm_model is not None,
            "lm_file": self.lm_path.name if (self.lm_model is not None and self.lm_path) else None,
            "load_ms": round(self.load_ms, 1),
        }

    def transliterate(
        self,
        text: str,
        beam_width: int = 4,
        use_lm_rerank: bool = True,
        lm_weight: float = 0.08,
        use_indic: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cleaned = clean_fr_text(text)
        if not cleaned:
            return {"input": text, "output": "", "chunks": 0, "latency_ms": 0.0, "candidates": []}

        doc_vec = torch.tensor(doc_signature(cleaned), dtype=torch.float32, device=self.device).unsqueeze(0)
        chunks = split_chunks(cleaned, char_limit=650)
        out_chunks: List[str] = []
        history_lm_ids: List[int] = []
        first_chunk_cands: List[Dict[str, Any]] = []

        for ci, chunk in enumerate(chunks):
            if self.has_casedoc:
                src_ids = encode_case_ids(chunk, self.proc, self.piece_table)
                self.model.encoder.embedding.current_doc = doc_vec
            else:
                src_ids = self.proc.encode_src_text(chunk.lower())
            src_t = torch.tensor([src_ids], dtype=torch.long, device=self.device)
            raw_beams = self.model.beam_search(src_t, beam_width=max(1, min(8, int(beam_width))))

            scored: List[Dict[str, Any]] = []
            seen = set()
            for seq_ids, beam_score in raw_beams:
                cand_txt = postprocess_arabic(self.proc.decode_tgt_ids(seq_ids), use_indic=use_indic)
                if not cand_txt or cand_txt in seen:
                    continue
                seen.add(cand_txt)
                lm_nll = None
                total = float(beam_score)
                if use_lm_rerank and self.lm_model is not None and self.lm_tok is not None and len(raw_beams) > 1:
                    c_ids = list(self.lm_tok.encode(cand_txt, out_type=int))
                    lm_nll = self.lm_model.score_nll(c_ids, history_ids=history_lm_ids, device=self.device)
                    # Normalize LM NLL per token so weight is stable across lengths
                    lm_per_tok = lm_nll / max(1, len(c_ids))
                    total = float(beam_score) - float(lm_weight) * lm_per_tok
                scored.append({
                    "text": cand_txt,
                    "beam_score": round(float(beam_score), 4),
                    "lm_nll": round(float(lm_nll), 2) if lm_nll is not None else None,
                    "combined_score": round(float(total), 4),
                })

            scored.sort(key=lambda d: d["combined_score"], reverse=True)
            best_txt = scored[0]["text"] if scored else ""
            out_chunks.append(best_txt)
            if self.lm_tok is not None and best_txt:
                history_lm_ids.extend(self.lm_tok.encode(best_txt, out_type=int))
                history_lm_ids = history_lm_ids[-360:]
            if ci == 0:
                first_chunk_cands = scored

        final_out = " ".join(c for c in out_chunks if c).strip()
        return {
            "input": cleaned,
            "output": final_out,
            "chunks": len(chunks),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "candidates": first_chunk_cands,
        }


if __name__ == "__main__":
    engine = ArabiziTransliterator()
    print("Engine:", json.dumps(engine.info(), ensure_ascii=False))
    samples = sys.argv[1:] if len(sys.argv) > 1 else [
        "ana 3ayz aroo7 el gam3a",
        "enta 3amel eh?",
        "ana mesh fahm el mawdoo3",
        "momken tesa3edny?",
        "E7na shaghaleen 3ala mashroo3 NLP fel gam3a w weselna le 2.122% CER! Ya rab negeeb a7san daraga.",
    ]
    for s in samples:
        res = engine.transliterate(s, beam_width=4, use_lm_rerank=True)
        print(f"\nIN : {s}")
        print(f"OUT: {res['output']}  ({res['latency_ms']} ms, chunks={res['chunks']})")
