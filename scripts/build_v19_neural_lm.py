"""Neural-LM + Source-Franco Phonetic + 352k Lexicon + Dropped-Clause/Latin-Span Super-Ensemble!
Uses local/checkpoints/best_lm.pt (25M-param 6-layer Egyptian Arabic Causal Transformer LM, strict=True)
at ~300 windows/sec on 10 CPU threads to score sentence-level semantic fluency of every disputed span!
"""
import sys, re, json, gzip, time, math
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import ROOT, INPUTS, MODELS, OUT, load, save
import sentencepiece as spm
from rapidfuzz.distance import Levenshtein as L
from super_ensemble import (
    metrics, repair_structural_anomalies, extract_span_candidates,
    train_and_oof, apply_non_overlapping_edits, to_indic
)
from phonetic_lexicon import build_lexicon
from build_v19_prec import edit_category
from build_v19_phonetic import add_source_franco_features, load_audit_full

class ArabicCausalLM(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, d_ff, max_len=1024):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, nhead, d_ff, dropout=0.0, activation='gelu', batch_first=True, norm_first=True)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        z = self.emb(x) * math.sqrt(self.d_model) + self.pe[:, :T]
        for b in self.blocks:
            z = b(z, src_mask=mask)
        return self.out(self.norm(z))

def load_neural_lm():
    ck = torch.load(MODELS / 'best_lm.pt', map_location='cpu', weights_only=True)
    sd = ck['model_state_dict']
    hp = ck['hyperparams']
    tok = spm.SentencePieceProcessor(model_proto=bytes(ck['tgt_tok_bytes']))
    V = sd['emb.weight'].shape[0]
    m = ArabicCausalLM(V, hp['d_model'], hp['nhead'], hp['layers'], hp['dim_feedforward'])
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m, tok

@torch.inference_mode()
def score_spans_neural_lm(lm_model, tok, anchor_docs, kept, active_mask=None):
    """Score sentence context windows (orig vs cand) using 25M Neural Egyptian Arabic Causal LM."""
    n = len(kept)
    feats = np.zeros((n, 4), dtype=np.float32)  # [lp_orig, lp_cand, delta_sum_lp, delta_mean_lp]
    indices = [i for i in range(n) if (active_mask is None or active_mask[i])]
    if not indices:
        return feats

    # Build ~60-char left + span + ~60-char right sentence windows (cut at word boundaries)
    seqs = []
    for idx in indices:
        di, s, e, cand, orig = kept[idx]
        doc = anchor_docs[di]
        lo = max(0, s - 65)
        if lo > 0:
            sp = doc.find(' ', lo, s)
            if sp != -1: lo = sp + 1
        hi = min(len(doc), e + 65)
        if hi < len(doc):
            sp = doc.rfind(' ', e, hi)
            if sp != -1: hi = sp
        w_orig = doc[lo:hi]
        w_cand = doc[lo:s] + cand + doc[e:hi]
        id_o = [1] + tok.encode(w_orig, out_type=int)[:44] + [2]
        id_c = [1] + tok.encode(w_cand, out_type=int)[:44] + [2]
        seqs.append((idx, id_o, id_c))

    # Flatten & sort by length for tight minimal padding!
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
        feats[idx] = [
            mean_lp[pos_k, 0], mean_lp[pos_k, 1],
            sum_lp[pos_k, 1] - sum_lp[pos_k, 0],
            mean_lp[pos_k, 1] - mean_lp[pos_k, 0],
        ]
    print(f"Neural LM scored {len(indices):,} disputed spans ({2*len(indices):,} windows) in {time.time()-t0:.1f}s", flush=True)
    return feats

def repair_dropped_and_latin_spans(docs, peers):
    """Surgically fix: (1) dropped multi-word clauses where >=5/7 peers agree identically,
    (2) leftover multi-word Latin spans where >=3/7 peers agree on Arabic transliteration."""
    out = list(docs)
    n_drop = n_lat = chars_fix = 0
    for i in range(len(out)):
        u = out[i].split()
        v = peers[0][i].split()
        new_w = []
        changed = False
        for op, i1, i2, j1, j2 in L.opcodes(u, v):
            if op == 'equal':
                new_w.extend(u[i1:i2])
                continue
            s1, s2 = ' '.join(u[i1:i2]), ' '.join(v[j1:j2])
            # 1. Dropped span (>= 8 chars, >= 5/7 peers have exact same text, avoid MSA-vs-dialect rewrites since s1 == '')
            if len(s1) == 0 and len(s2) >= 8:
                sup = sum(s2 in p[i] for p in peers)
                if sup >= 5:
                    new_w.extend(v[j1:j2])
                    n_drop += 1; chars_fix += len(s2); changed = True
                    continue
            # 2. Multi-word or long leftover Latin span where >= 3/7 peers transliterated cleanly to Arabic
            if re.search('[A-Za-z]{2,}', s1) and not re.search('[A-Za-z]', s2) and re.search('[ء-ي]', s2):
                sup = sum(s2 in p[i] for p in peers)
                if sup >= 3:
                    new_w.extend(v[j1:j2])
                    n_lat += 1; chars_fix += L.distance(s1, s2); changed = True
                    continue
            new_w.extend(u[i1:i2])
        if changed:
            out[i] = ' '.join(new_w)
    print(f"Dropped-clause & Latin-span guard: fixed {n_drop} dropped clauses + {n_lat} Latin spans ({chars_fix:,} chars)", flush=True)
    return out

if __name__ == '__main__':
    lm_model, lm_tok = load_neural_lm()
    lex = build_lexicon(460000)

    audit_tags = ['ens3', 'doc320', 'doc245', 'baseline12', 'p7solo', 'v6solo', 'e1ft', 'e2ft']
    audit_dict = {}
    fr_audit = refs = None
    for tag in audit_tags:
        _, frs, r, p = load_audit_full(tag)
        if refs is None: fr_audit, refs = frs, r
        audit_dict[tag] = p
    bpaths_audit = {t: INPUTS / f'{t}_audit.jsonl.gz' for t in ['ens3', 'doc320', 'doc245', 'baseline12', 'e1ft', 'e2ft']}

    print("\n=== 1. AUDIT WITH NEURAL CAUSAL LM + SOURCE-FRANCO PHONETIC + 352K LEXICON (doc320 anchor) ===", flush=True)
    kept_d, X_d0, Y_d, _ = extract_span_candidates(audit_dict['doc320'], audit_dict, audit_tags, bpaths_audit, refs=refs)
    X_d1 = add_source_franco_features(fr_audit, audit_dict['doc320'], kept_d, X_d0, lex)
    lm_d = score_spans_neural_lm(lm_model, lm_tok, audit_dict['doc320'], kept_d)
    X_d = np.hstack([X_d1, lm_d]).astype(np.float32)
    models_d, oof_d, best_d = train_and_oof(refs, audit_dict['doc320'], kept_d, X_d, Y_d, n_folds=5)

    imp = np.mean([m.feature_importance(importance_type='gain') for m in models_d], axis=0)
    tot_imp = imp.sum()
    print(f"Neural Causal LM 4 features share of TOTAL LightGBM gain: {100*imp[-4:].sum()/tot_imp:.2f}% | individual: {[round(float(x),1) for x in imp[-4:]]}", flush=True)

    print("\n=== 2. AUDIT WITH NEURAL CAUSAL LM + SOURCE-FRANCO PHONETIC (ens3 anchor) ===", flush=True)
    kept_e, X_e0, Y_e, _ = extract_span_candidates(audit_dict['ens3'], audit_dict, audit_tags, bpaths_audit, refs=refs)
    X_e1 = add_source_franco_features(fr_audit, audit_dict['ens3'], kept_e, X_e0, lex)
    lm_e = score_spans_neural_lm(lm_model, lm_tok, audit_dict['ens3'], kept_e)
    X_e = np.hstack([X_e1, lm_e]).astype(np.float32)
    models_e, oof_e, best_e = train_and_oof(refs, audit_dict['ens3'], kept_e, X_e, Y_e, n_folds=5)

    # Also fit non-LM base models so we can pre-filter top 22k test candidates cleanly in <2 min!
    models_pre, _, _ = train_and_oof(refs, audit_dict['doc320'], kept_d, X_d1, Y_d, n_folds=5)

    # Apply to TEST anchored on team2156 (2.156%)!
    fr_test = load('test')
    t2156 = load('team2156')
    p9, v5, v6, t2281 = load('p9'), load('v5'), load('v6'), load('team2281')
    test_dict = {
        'ens3': load('ens3'), 'doc320': load('doc320'), 'doc245': load('doc245'),
        'baseline12': load('ctx320'), 'p7solo': t2156, 'v6solo': v6,
        'e1ft': load('e1ft'), 'e2ft': load('e2ft'),
    }
    peers_guard = [test_dict['ens3'], test_dict['doc320'], test_dict['doc245'], v6, p9, v5, test_dict['e1ft']]
    anchor_clean = [to_indic(s) for s in repair_structural_anomalies(t2156, peers_guard)]
    anchor_clean = repair_dropped_and_latin_spans(anchor_clean, peers_guard)

    bpaths_test = {
        'ens3': INPUTS / 'ens3_test.jsonl.gz', 'doc320': INPUTS / 'doc320_test.jsonl.gz',
        'doc245': INPUTS / 'doc245_test.jsonl.gz', 'baseline12': INPUTS / 'ctx320.jsonl.gz',
        'e1ft': INPUTS / 'e1ft_test.jsonl.gz', 'e2ft': INPUTS / 'e2ft_test.jsonl.gz',
    }
    t_kept, t_X0, _, _ = extract_span_candidates(anchor_clean, test_dict, audit_tags, bpaths_test, refs=None)
    t_X1 = add_source_franco_features(fr_test, anchor_clean, t_kept, t_X0, lex)
    pre_score = np.mean([m.predict(t_X1, num_threads=4) for m in models_pre], axis=0)
    # Score ALL plausible candidates (pre_score > -0.08 -> ~20k spans = ~120s on 10 CPU cores!) with 25M Neural LM!
    active = pre_score > -0.08
    print(f"Pre-filtered {active.sum():,} / {len(t_kept):,} test spans for 25M Neural Egyptian Arabic LM scoring", flush=True)
    lm_t = score_spans_neural_lm(lm_model, lm_tok, anchor_clean, t_kept, active_mask=active)
    t_X = np.hstack([t_X1, lm_t]).astype(np.float32)

    pred_lm = 0.50 * np.mean([m.predict(t_X, num_threads=4) for m in models_d], axis=0) + \
              0.50 * np.mean([m.predict(t_X, num_threads=4) for m in models_e], axis=0)
    # Blend neural-LM prediction with pre_score (zero-variance stabilization!)
    t_pred = 0.70 * pred_lm + 0.30 * pre_score
    t_pred[~active] = -99.0

    BLOCK = {'tanween_order', 'hamza_add', 'ta_marbuta', 'hamza_swap'}
    extra_models = [p9, v5, t2281]
    adj = t_pred.copy()
    for idx, (di, s, e, cand, orig) in enumerate(t_kept):
        if not active[idx]: continue
        cat = edit_category(orig, cand)
        if cat in BLOCK:
            adj[idx] = -99.0; continue
        if cat == 'hamza_drop': adj[idx] -= 0.12
        elif cat == 'diacritic_tatweel': adj[idx] -= 0.06
        elif cat == 'latin_fix': adj[idx] += 0.25
        c_str, o_str = cand.strip(), orig.strip()
        if len(c_str) >= 2 and len(o_str) >= 2:
            ctx_l = anchor_clean[di][max(0, s-14):s]
            ctx_r = anchor_clean[di][e:min(len(anchor_clean[di]), e+14)]
            lw = ctx_l.split()[-1] + ' ' if ctx_l.split() else ''
            rw = ' ' + ctx_r.split()[0] if ctx_r.split() else ''
            sup_c = sum((lw + c_str + rw) in m[di] for m in extra_models)
            sup_o = sum((lw + o_str + rw) in m[di] for m in extra_models)
            adj[idx] += 0.04 * (sup_c - sup_o)

    out_docs, n_ap = apply_non_overlapping_edits(anchor_clean, t_kept, adj, threshold=0.20)
    out_docs = [to_indic(s) for s in out_docs]
    save('v19_neural_lm', out_docs)

    v_prev = load('v19_team_prec')
    d_t = sum(L.distance(a, b) for a, b in zip(t2156, out_docs))
    d_p = sum(L.distance(a, b) for a, b in zip(v_prev, out_docs))
    print(f"Saved v19_neural_lm.csv | applied={n_ap} spans | dist_to_team2156={d_t:,} ({100*d_t/sum(len(x) for x in t2156):.3f}%) | dist_to_v19_team_prec={d_p:,}")
