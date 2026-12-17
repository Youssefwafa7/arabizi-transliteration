"""Phase-2 Quad-Neural Teacher-Forced Bayesian Scorers (100% zero-leakage on dev / 480 AUDIT_IDS):
  1. best_egyptian_causal_lm_phase2.pt : 25M Multi-Sentence Egyptian Causal LM (PPL 49.39 vs 63.62!)
  2. best_reverse_ar2fr_phase2.pt      : 34M Phase-2 Reverse Arabic->Franco Conformer (P(Fr|Ar))
  3. best_E2_clean_phase2.pt           : 68.5M Char->BPE-2k + Hybrid CTC (4.888% Dev-TA, w_ctc=0.45, gated OFF on Latin!)
  4. best_E1_phase2.pt                 : 78M Phase-2 BPE-6k + Hybrid CTC (independent v4_6k tokenizer!)
Uses 1x-encode / 2x-decode trick on forward CTC models so each disputed span only runs the encoder ONCE (2x faster!).
"""
import sys, re, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sentencepiece as spm
from data import MODELS
import net
from super_ensemble import TOKEN_RE
from phonetic_lexicon import align_doc_words

CKPT_DIR = MODELS
LATIN_RE = re.compile(r'[A-Za-z]')

def _clean_sd(raw_sd):
    sd = {}
    for k, v in raw_sd.items():
        ck = k[10:] if k.startswith('_orig_mod.') else (k[7:] if k.startswith('module.') else k)
        if not ck.endswith('.pos_enc.pe'):
            sd[ck] = v
    return sd

def load_conformer_any(pt_name):
    ckpt = torch.load(CKPT_DIR / pt_name, map_location='cpu', weights_only=True)
    sd = _clean_sd(ckpt.get('model_state_dict') or ckpt.get('state_dict'))
    proc = net.UnifiedTextProcessor.from_checkpoint(ckpt)
    src_v, d_m = sd['encoder.embedding.weight'].shape
    tgt_v, _ = sd['decoder.embedding.weight'].shape
    enc_l = len({int(k.split('.')[2]) for k in sd if k.startswith('encoder.layers.')})
    dec_l = len({int(k.split('.')[2]) for k in sd if k.startswith('decoder.layers.')})
    d_ff = int(sd['encoder.layers.0.ffn1.net.1.weight'].shape[0])
    conv_k = int(sd['encoder.layers.0.conv_module.depthwise_conv.weight'].shape[2])
    use_ctc = ('ctc_proj.weight' in sd)
    ctc_up = (int(sd['ctc_up.weight'].shape[0]) // int(d_m)) if ('ctc_up.weight' in sd) else 1
    hp = ckpt.get('hyperparams', {}) or {}
    nh = int(hp.get('nhead', 8 if d_m % 8 == 0 else (6 if d_m % 6 == 0 else 4)))
    enc = net.ConformerEncoder(src_v, int(d_m), nh, enc_l, d_ff, conv_k)
    dec = net.PreLNTransformerDecoder(tgt_v, int(d_m), nh, dec_l, d_ff)
    m = net.Seq2SeqConformerV4(enc, dec, use_ctc=use_ctc, ctc_upsample=ctc_up).eval()
    m.load_state_dict(sd, strict=True)
    return m, proc, ckpt

class CausalLMBlockV5(nn.Module):
    def __init__(self, d_model, nhead, d_ff, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = net.SDPAMultiHeadAttention(d_model, nhead, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        x = x + self.self_attn.forward_self(self.norm1(x), is_causal=True)
        x = x + self.ffn(self.norm2(x))
        return x

class EgyptianCausalLMv5(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, d_ff, max_len=1024):
        super().__init__()
        self.embed_scale = math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = net.SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=0.0)
        self.layers = nn.ModuleList([CausalLMBlockV5(d_model, nhead, d_ff, dropout=0.0) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        z = self.pos_enc(self.embedding(x) * self.embed_scale, 0)
        for layer in self.layers:
            z = layer(z)
        return self.fc_out(self.final_norm(z))

def load_lm_phase2():
    ckpt = torch.load(CKPT_DIR / 'best_egyptian_causal_lm_phase2.pt', map_location='cpu', weights_only=True)
    sd = _clean_sd(ckpt['model_state_dict'])
    hp = ckpt.get('hyperparams', {}) or {}
    tok_key = next(k for k in ('tgt_tok_bytes', 'spm_bytes', 'tok_bytes', 'src_tok_bytes') if k in ckpt)
    tok = spm.SentencePieceProcessor(model_proto=bytes(ckpt[tok_key]))
    V, d_m = sd['embedding.weight'].shape
    n_layers = len({int(k.split('.')[1]) for k in sd if k.startswith('layers.')})
    d_ff = int(sd['layers.0.ffn.0.weight'].shape[0])
    nh = int(hp.get('nhead', 8 if d_m % 8 == 0 else 6))
    m = EgyptianCausalLMv5(V, int(d_m), nh, n_layers, d_ff).eval()
    m.load_state_dict(sd, strict=True)
    return m, tok

@torch.inference_mode()
def score_spans_lm_phase2(lm_model, tok, anchor_docs, kept, active_mask=None):
    """Multi-sentence (±90 chars) scoring using upgraded PPL-49.39 Egyptian Causal LM Phase 2."""
    n = len(kept)
    feats = np.zeros((n, 4), dtype=np.float32)
    indices = [i for i in range(n) if (active_mask is None or active_mask[i])]
    if not indices:
        return feats
    seqs = []
    for idx in indices:
        di, s, e, cand, orig = kept[idx]
        doc = anchor_docs[di]
        lo = max(0, s - 90)
        if lo > 0:
            sp = doc.find(' ', lo, s)
            if sp != -1: lo = sp + 1
        hi = min(len(doc), e + 90)
        if hi < len(doc):
            sp = doc.rfind(' ', e, hi)
            if sp != -1: hi = sp
        w_orig = doc[lo:hi]
        w_cand = doc[lo:s] + cand + doc[e:hi]
        id_o = [1] + tok.encode(w_orig, out_type=int)[:60] + [2]
        id_c = [1] + tok.encode(w_cand, out_type=int)[:60] + [2]
        seqs.append((idx, id_o, id_c))

    flat = []
    for pos_k, (idx, id_o, id_c) in enumerate(seqs):
        flat.append((len(id_o), pos_k, 0, id_o))
        flat.append((len(id_c), pos_k, 1, id_c))
    flat.sort(key=lambda t: t[0])

    sum_lp = np.zeros((len(seqs), 2), dtype=np.float32)
    mean_lp = np.zeros((len(seqs), 2), dtype=np.float32)
    t0 = time.time()
    bs = 128
    for k in range(0, len(flat), bs):
        batch = flat[k:k+bs]
        ml = max(t[0] for t in batch)
        x = torch.zeros((len(batch), ml), dtype=torch.long)
        for bi, (_, _, _, ids) in enumerate(batch):
            x[bi, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        logits = lm_model(x[:, :-1])
        tgt = x[:, 1:]
        tok_nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=0, reduction='none').view(len(batch), -1)
        valid = tgt.ne(0)
        tot = -tok_nll.sum(dim=1).numpy()
        cnt = valid.sum(dim=1).clamp(min=1).numpy()
        for bi, (_, pos_k, side, _) in enumerate(batch):
            sum_lp[pos_k, side] = tot[bi]
            mean_lp[pos_k, side] = tot[bi] / cnt[bi]

    for pos_k, (idx, _, _) in enumerate(seqs):
        feats[idx] = [mean_lp[pos_k, 0], mean_lp[pos_k, 1], sum_lp[pos_k, 1] - sum_lp[pos_k, 0], mean_lp[pos_k, 1] - mean_lp[pos_k, 0]]
    print(f"LM-Phase2 (PPL 49.39) scored {len(indices):,} spans in {time.time()-t0:.1f}s", flush=True)
    return feats

def load_reverse_phase2():
    m, proc, _ = load_conformer_any('best_reverse_ar2fr_phase2.pt')
    # Auto-detect whether src_tok or tgt_tok is Arabic using a 1-sentence sanity probe!
    def probe(s_tok, t_tok):
        S = torch.tensor([list(s_tok.encode('عامل ايه النهاردة يا صاحبي', out_type=int))], dtype=torch.long)
        T = torch.tensor([[1] + list(t_tok.encode('3amel eh elnaharda ya sa7by', out_type=int)) + [2]], dtype=torch.long)
        with torch.inference_mode():
            mem, val_m, ckv = m.encode(S)
            logits = m.decoder.fc_out(m.decoder(T[:, :-1], ckv, val_m[:, None, None, :]))
            return -float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), T[:, 1:].reshape(-1), ignore_index=0))
    sc_norm = probe(proc.src_tok, proc.tgt_tok)
    sc_swap = probe(proc.tgt_tok, proc.src_tok)
    if sc_swap > sc_norm:
        print(f"Reverse-Phase2 loaded (swapped tok: {sc_swap:.3f} vs {sc_norm:.3f})", flush=True)
        return m, proc.tgt_tok, proc.src_tok
    print(f"Reverse-Phase2 loaded (normal tok: {sc_norm:.3f} vs {sc_swap:.3f})", flush=True)
    return m, proc.src_tok, proc.tgt_tok

@torch.inference_mode()
def score_spans_forward_ctc(model, proc, fr_docs, anchor_docs, kept, active_mask=None, w_ctc=0.45, gate_latin=True, label='E2p2'):
    """Teacher-forced forward Decoder + CTC scoring on ±3-word aligned windows!
    Encodes each span's Franco window ONCE and scores both orig & cand (2x faster!).
    Returns 6 features: [dec_o, dec_c, delta_dec, ctc_o, ctc_c, delta_joint(1-w)*dec + w*ctc].
    If gate_latin=True, spans containing [A-Za-z] are strictly gated OFF (0.0).
    """
    n = len(kept)
    feats = np.zeros((n, 6), dtype=np.float32)
    by_doc = {}
    n_gated = 0
    for idx, (di, s, e, cand, orig) in enumerate(kept):
        if active_mask is not None and not active_mask[idx]:
            continue
        if gate_latin and (LATIN_RE.search(orig) or LATIN_RE.search(cand)):
            n_gated += 1
            continue
        by_doc.setdefault(di, []).append((idx, s, e, cand, orig))
    if not by_doc:
        return feats

    is_char_src = proc.mode.startswith('char_')
    max_s = 140 if is_char_src else 44
    max_t = 56 if proc.tgt_vocab_size <= 2500 else 44

    seqs = []
    for di, items in by_doc.items():
        base = anchor_docs[di]
        fr_text = fr_docs[di]
        matches = list(TOKEN_RE.finditer(base))
        if not matches:
            continue
        ar_words = [m.group(0) for m in matches]
        starts = [m.start() for m in matches]
        ends = [m.end() for m in matches]
        aligned_fr = align_doc_words(fr_text, ar_words)

        for idx, s, e, cand, orig in items:
            ti0 = min(range(len(starts)), key=lambda k: abs(starts[k] - s))
            ti1 = ti0 + 1
            while ti1 < len(ends) and ends[ti1 - 1] < e:
                ti1 += 1
            lo_t = max(0, ti0 - 3)
            hi_t = min(len(ar_words), ti1 + 3)

            fr_pieces = []
            for k in range(lo_t, hi_t):
                fp = aligned_fr[k].strip()
                if fp and (not fr_pieces or fr_pieces[-1] != fp):
                    fr_pieces.append(fp)
            fr_win = ' '.join(fr_pieces).strip()
            if not fr_win:
                continue
            lo_c, hi_c = starts[lo_t], ends[hi_t - 1]
            ar_o = base[lo_c:hi_c].strip()
            ar_c = (base[lo_c:s] + cand + base[e:hi_c]).strip()
            if not ar_o or not ar_c:
                continue

            s_ids = proc.encode_src_text(fr_win.lower(), max_len=max_s)
            t_o = proc.encode_tgt_text(ar_o, max_len=max_t)
            t_c = proc.encode_tgt_text(ar_c, max_len=max_t)
            seqs.append((len(s_ids), idx, s_ids, t_o, t_c))

    seqs.sort(key=lambda t: t[0])
    t0 = time.time()
    bs = 64
    for k in range(0, len(seqs), bs):
        batch = seqs[k:k+bs]
        B = len(batch)
        ms = max(len(t[2]) for t in batch)
        mt = max(max(len(t[3]), len(t[4])) for t in batch)
        S = torch.zeros((B, ms), dtype=torch.long)
        T = torch.zeros((2 * B, mt), dtype=torch.long)
        for bi, (_, _, s_ids, t_o, t_c) in enumerate(batch):
            S[bi, :len(s_ids)] = torch.tensor(s_ids, dtype=torch.long)
            T[bi, :len(t_o)] = torch.tensor(t_o, dtype=torch.long)
            T[B + bi, :len(t_c)] = torch.tensor(t_c, dtype=torch.long)

        # Encode Franco ONCE!
        mem, val_m, ckv = model.encode(S)
        # Duplicate cross_kv for [orig_batch, cand_batch]
        ckv2 = [(torch.cat([kc, kc], dim=0), torch.cat([vc, vc], dim=0)) for kc, vc in ckv]
        vm2 = torch.cat([val_m, val_m], dim=0)
        logits = model.decoder.fc_out(model.decoder(T[:, :-1], ckv2, vm2[:, None, None, :]))
        y = T[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=0, reduction='none').view(2 * B, -1)
        cnt = y.ne(0).sum(dim=1).clamp(min=1).float()
        dec_lp = (-nll.sum(dim=1) / cnt).numpy()

        # CTC length-normalized log-prob from the SAME encoded memory!
        ctc_lp_arr = np.zeros(2 * B, dtype=np.float32)
        if model.use_ctc and model.ctc_proj is not None:
            ctc_logp = F.log_softmax(model.compute_ctc_logits(mem).float(), dim=-1)  # (B, S*up, V)
            in_lens = (val_m.sum(dim=1) * model.ctc_upsample).long().tolist()
            flat_tgts = []; tgt_lens = []; valid_b = []; valid_idx = []; valid_in = []
            for side in (0, 1):
                for bi in range(B):
                    seq_t = batch[bi][3 if side == 0 else 4][1:-1]  # strip SOS/EOS
                    seq_t = [x for x in seq_t if x not in (0, 1, 2, 3)]
                    tl = len(seq_t)
                    avail = in_lens[bi]
                    if tl > 0 and avail >= tl + sum(1 for a, b in zip(seq_t[:-1], seq_t[1:]) if a == b):
                        flat_tgts.extend(seq_t)
                        tgt_lens.append(tl)
                        valid_b.append(bi)
                        valid_idx.append(side * B + bi)
                        valid_in.append(avail)
            if valid_idx:
                lp_sub = ctc_logp.index_select(0, torch.tensor(valid_b, dtype=torch.long)).transpose(0, 1).contiguous()
                losses = F.ctc_loss(
                    lp_sub,
                    torch.tensor(flat_tgts, dtype=torch.long),
                    torch.tensor(valid_in, dtype=torch.long),
                    torch.tensor(tgt_lens, dtype=torch.long),
                    blank=0, reduction='none', zero_infinity=True
                ).numpy()
                for vi, lv, tl in zip(valid_idx, losses, tgt_lens):
                    if math.isfinite(float(lv)):
                        ctc_lp_arr[vi] = -float(lv) / float(tl)

        for bi, (_, idx, _, _, _) in enumerate(batch):
            do, dc = float(dec_lp[bi]), float(dec_lp[B + bi])
            co, cc = float(ctc_lp_arr[bi]), float(ctc_lp_arr[B + bi])
            d_dec = dc - do
            d_ctc = cc - co
            d_joint = (1.0 - w_ctc) * d_dec + w_ctc * d_ctc
            feats[idx] = [do, dc, d_dec, co, cc, d_joint]

    print(f"{label} (w_ctc={w_ctc}, latin_gated={n_gated}) scored {len(seqs):,} spans in {time.time()-t0:.1f}s", flush=True)
    return feats
