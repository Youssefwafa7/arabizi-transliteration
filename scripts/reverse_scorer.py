"""74.4M Neural Reverse Arabic->Franco Conformer Scorer (best_reverse.pt).
Implements exact Bayesian noisy-channel likelihood P(Franco | Arabic) on ±3-word aligned windows!
Verified strict=True load with swapped tokenizers: tgt_tok (Arabic) -> encoder, src_tok (Franco) -> decoder.
"""
import sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from data import MODELS
import net
from super_ensemble import TOKEN_RE
from phonetic_lexicon import align_doc_words

def load_reverse_model():
    ckpt = torch.load(MODELS / 'best_reverse.pt', map_location='cpu', weights_only=True)
    sd = {k: v for k, v in ckpt['model_state_dict'].items() if not k.endswith('.pos_enc.pe')}
    proc = net.UnifiedTextProcessor.from_checkpoint(ckpt)
    enc = net.ConformerEncoder(sd['encoder.embedding.weight'].shape[0], 512, 8, 8, 2048, 7)
    dec = net.PreLNTransformerDecoder(sd['decoder.embedding.weight'].shape[0], 512, 8, 4, 2048)
    m = net.Seq2SeqConformerV4(enc, dec, use_ctc=False).eval()
    m.load_state_dict(sd, strict=True)
    # Verified orientation: tgt_tok is Arabic (encoder input), src_tok is Franco (decoder target)!
    return m, proc.tgt_tok, proc.src_tok

@torch.inference_mode()
def score_spans_reverse_conformer(rev_model, ar_tok, fr_tok, fr_docs, anchor_docs, kept, active_mask=None):
    """Score ±3-word aligned windows with P(Franco | Arabic) via 74.4M Reverse Conformer."""
    n = len(kept)
    feats = np.zeros((n, 4), dtype=np.float32)  # [rev_mean_o, rev_mean_c, rev_delta_sum, rev_delta_mean]
    by_doc = {}
    for idx, (di, s, e, cand, orig) in enumerate(kept):
        if active_mask is None or active_mask[idx]:
            by_doc.setdefault(di, []).append((idx, s, e, cand, orig))
    if not by_doc:
        return feats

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
            # Find token range [ti0, ti1) overlapping [s, e]
            ti0 = 0
            best_d = 10**9
            for ti, st in enumerate(starts):
                d = abs(st - s)
                if d < best_d:
                    best_d = d; ti0 = ti
            ti1 = ti0 + 1
            while ti1 < len(ends) and ends[ti1 - 1] < e:
                ti1 += 1
            lo_t = max(0, ti0 - 3)
            hi_t = min(len(ar_words), ti1 + 3)

            # Deduplicate repeated adjacent aligned Franco spans cleanly
            fr_pieces = []
            for k in range(lo_t, hi_t):
                fp = aligned_fr[k].strip()
                if fp and (not fr_pieces or fr_pieces[-1] != fp):
                    fr_pieces.append(fp)
            fr_win = ' '.join(fr_pieces).strip()
            if not fr_win:
                continue

            lo_c = starts[lo_t]
            hi_c = ends[hi_t - 1]
            ar_orig = base[lo_c:hi_c].strip()
            ar_cand = (base[lo_c:s] + cand + base[e:hi_c]).strip()
            if not ar_orig or not ar_cand:
                continue

            s_o = list(ar_tok.encode(ar_orig, out_type=int))[:40] or [3]
            s_c = list(ar_tok.encode(ar_cand, out_type=int))[:40] or [3]
            t_f = [1] + (list(fr_tok.encode(fr_win, out_type=int))[:40] or [3]) + [2]
            seqs.append((idx, s_o, s_c, t_f))

    flat = []
    for pos_k, (idx, s_o, s_c, t_f) in enumerate(seqs):
        flat.append((len(s_o) + len(t_f), pos_k, 0, s_o, t_f))
        flat.append((len(s_c) + len(t_f), pos_k, 1, s_c, t_f))
    flat.sort(key=lambda t: t[0])

    sum_lp = np.zeros((len(seqs), 2), dtype=np.float32)
    mean_lp = np.zeros((len(seqs), 2), dtype=np.float32)
    t0 = time.time()
    bs = 96
    for k in range(0, len(flat), bs):
        batch = flat[k:k+bs]
        ms = max(len(t[3]) for t in batch)
        mt = max(len(t[4]) for t in batch)
        S = torch.zeros((len(batch), ms), dtype=torch.long)
        T = torch.zeros((len(batch), mt), dtype=torch.long)
        for bi, (_, _, _, s_ids, t_ids) in enumerate(batch):
            S[bi, :len(s_ids)] = torch.tensor(s_ids, dtype=torch.long)
            T[bi, :len(t_ids)] = torch.tensor(t_ids, dtype=torch.long)
        mem, val_m, ckv = rev_model.encode(S)
        logits = rev_model.decoder.fc_out(rev_model.decoder(T[:, :-1], ckv, val_m[:, None, None, :]))
        y = T[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=0, reduction='none').view(len(batch), -1)
        tot = -nll.sum(dim=1).numpy()
        cnt = y.ne(0).sum(dim=1).clamp(min=1).numpy()
        for bi, (_, pos_k, side, _, _) in enumerate(batch):
            sum_lp[pos_k, side] = tot[bi]
            mean_lp[pos_k, side] = tot[bi] / cnt[bi]

    for pos_k, (idx, _, _, _) in enumerate(seqs):
        feats[idx] = [
            mean_lp[pos_k, 0], mean_lp[pos_k, 1],
            sum_lp[pos_k, 1] - sum_lp[pos_k, 0],
            mean_lp[pos_k, 1] - mean_lp[pos_k, 0],
        ]
    print(f"Reverse Conformer scored {len(seqs):,} spans ({2*len(seqs):,} windows) in {time.time()-t0:.1f}s", flush=True)
    return feats
