"""Source-Grounded Super-Ensemble: Adds 15 Franco-to-Arabic Phonetic + 352k Training-Only Lexicon + Arabizi-Numeral Clue features
to our 11-model 6-beam span-level LightGBM super-ensemble! Verified via strict 5-fold OOF on the 480 disjoint dev audit docs."""
import sys, re, json, gzip, time, math
from collections import Counter
from pathlib import Path
import numpy as np
from data import ROOT, INPUTS, OUT, load, save
from super_ensemble import (
    metrics, repair_structural_anomalies, extract_span_candidates,
    train_and_oof, apply_non_overlapping_edits, to_indic, TOKEN_RE
)
from phonetic_lexicon import (
    build_lexicon, align_doc_words, phon_sim, arabizi_clue_score, lex_logprob
)
from build_v19_prec import edit_category
from rapidfuzz.distance import Levenshtein as L

def add_source_franco_features(fr_docs, anchor_docs, kept, X, lex):
    """Align each document's Franco source text to anchor tokens and append 15 source-grounded phonetic/lexicon features."""
    t0 = time.time()
    # Group kept indices by doc_i so we align each document ONCE!
    by_doc = {}
    for idx, (di, s, e, cand, orig) in enumerate(kept):
        by_doc.setdefault(di, []).append((idx, s, e, cand, orig))

    extra = np.zeros((len(kept), 16), dtype=np.float32)
    for di, items in by_doc.items():
        base = anchor_docs[di]
        fr_text = fr_docs[di]
        matches = list(TOKEN_RE.finditer(base))
        ar_toks = [m.group(0) for m in matches]
        if not ar_toks:
            continue
        # Map char start -> token index
        start_to_ti = {m.start(): ti for ti, m in enumerate(matches)}
        aligned_fr = align_doc_words(fr_text, ar_toks)

        for idx, s, e, cand, orig in items:
            # Find aligned Franco span covering [s, e]
            ti = start_to_ti.get(s)
            if ti is None:
                # Nearest token start
                ti = min(range(len(matches)), key=lambda k: abs(matches[k].start() - s))
            fr_span = aligned_fr[ti]
            # If multi-word orig, include next aligned Franco token if distinct
            n_orig_w = len(orig.strip().split())
            if n_orig_w >= 2 and ti + 1 < len(aligned_fr) and aligned_fr[ti + 1] != fr_span:
                fr_span = (fr_span + ' ' + aligned_fr[ti + 1]).strip()

            a_c, b_c = orig.strip(), cand.strip()
            ps_a = phon_sim(fr_span, a_c) if a_c else 0.0
            ps_b = phon_sim(fr_span, b_c) if b_c else 0.0
            cl_a = arabizi_clue_score(fr_span, a_c) if a_c else 0.0
            cl_b = arabizi_clue_score(fr_span, b_c) if b_c else 0.0
            lp_a, cnt_a, tot_f = lex_logprob(lex, fr_span, a_c) if a_c else (-5.0, 0.0, 0.0)
            lp_b, cnt_b, tot_f2 = lex_logprob(lex, fr_span, b_c) if b_c else (-5.0, 0.0, 0.0)
            tot_f = max(tot_f, tot_f2)

            extra[idx] = [
                ps_a, ps_b, ps_b - ps_a,
                cl_a, cl_b, cl_b - cl_a,
                lp_a, lp_b, lp_b - lp_a,
                cnt_a, cnt_b, cnt_b - cnt_a,
                tot_f,
                float(any(c.isupper() for c in fr_span)),
                float(any(c in '2356789' for c in fr_span)),
                float(len(fr_span)),
            ]
    print(f"Computed 16 source-Franco phonetic+lexicon features for {len(kept):,} spans across {len(by_doc)} docs in {time.time()-t0:.1f}s", flush=True)
    return np.hstack([X, extra]).astype(np.float32)

def load_audit_full(tag):
    with gzip.open(INPUTS / f'{tag}_audit.json.gz', 'rt', encoding='utf8') as f:
        rows = json.load(f)
    # Each row: (id, src_franco, ref_arabic, pred_arabic)
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows]

if __name__ == '__main__':
    lex = build_lexicon(460000)
    audit_tags = ['ens3', 'doc320', 'doc245', 'baseline12', 'p7solo', 'v6solo', 'e1ft', 'e2ft']
    audit_dict = {}
    fr_audit = refs = None
    for tag in audit_tags:
        _, frs, r, p = load_audit_full(tag)
        if refs is None:
            fr_audit, refs = frs, r
        audit_dict[tag] = p
    bpaths_audit = {t: INPUTS / f'{t}_audit.jsonl.gz' for t in ['ens3', 'doc320', 'doc245', 'baseline12', 'e1ft', 'e2ft']}

    print("\n=== 1. AUDIT WITH SOURCE-FRANCO PHONETIC + 352K LEXICON (doc320 anchor) ===", flush=True)
    kept_d, X_d0, Y_d, rg_d = extract_span_candidates(audit_dict['doc320'], audit_dict, audit_tags, bpaths_audit, refs=refs)
    X_d = add_source_franco_features(fr_audit, audit_dict['doc320'], kept_d, X_d0, lex)
    models_d, oof_d, best_d = train_and_oof(refs, audit_dict['doc320'], kept_d, X_d, Y_d, n_folds=5)

    print("\n=== 2. AUDIT WITH SOURCE-FRANCO PHONETIC + 352K LEXICON (ens3 anchor) ===", flush=True)
    kept_e, X_e0, Y_e, rg_e = extract_span_candidates(audit_dict['ens3'], audit_dict, audit_tags, bpaths_audit, refs=refs)
    X_e = add_source_franco_features(fr_audit, audit_dict['ens3'], kept_e, X_e0, lex)
    models_e, oof_e, best_e = train_and_oof(refs, audit_dict['ens3'], kept_e, X_e, Y_e, n_folds=5)

    # Check feature importance of our new Franco features!
    imp = np.mean([m.feature_importance(importance_type='gain') for m in models_d], axis=0)
    new_names = ['ps_a','ps_b','d_ps','cl_a','cl_b','d_cl','lp_a','lp_b','d_lp','cnt_a','cnt_b','d_cnt','tot_f','fr_up','fr_dig','fr_len']
    tot_imp = imp.sum()
    new_imp = imp[-16:].sum()
    print(f"\nSource-Franco features share of TOTAL LightGBM gain: {100*new_imp/tot_imp:.1f}%!")
    for name, val in sorted(zip(new_names, imp[-16:]), key=lambda x: -x[1])[:8]:
        print(f"  {name:8s}: gain={val:.1f} ({100*val/tot_imp:.2f}%)")

    # Apply to TEST anchored on team2156 (2.156%)!
    fr_test = load('test')
    t2156 = load('team2156')
    p9, v5, v6, t2281 = load('p9'), load('v5'), load('v6'), load('team2281')
    test_dict = {
        'ens3': load('ens3'), 'doc320': load('doc320'), 'doc245': load('doc245'),
        'baseline12': load('ctx320'), 'p7solo': t2156, 'v6solo': v6,
        'e1ft': load('e1ft'), 'e2ft': load('e2ft'),
    }
    peers_guard = [test_dict['ens3'], test_dict['doc320'], test_dict['doc245'], p9, v5, v6, test_dict['e1ft']]
    anchor_clean = [to_indic(s) for s in repair_structural_anomalies(t2156, peers_guard)]

    bpaths_test = {
        'ens3': INPUTS / 'ens3_test.jsonl.gz', 'doc320': INPUTS / 'doc320_test.jsonl.gz',
        'doc245': INPUTS / 'doc245_test.jsonl.gz', 'baseline12': INPUTS / 'ctx320.jsonl.gz',
        'e1ft': INPUTS / 'e1ft_test.jsonl.gz', 'e2ft': INPUTS / 'e2ft_test.jsonl.gz',
    }
    t_kept, t_X0, _, _ = extract_span_candidates(anchor_clean, test_dict, audit_tags, bpaths_test, refs=None)
    t_X = add_source_franco_features(fr_test, anchor_clean, t_kept, t_X0, lex)

    t_pred = 0.50 * np.mean([m.predict(t_X, num_threads=4) for m in models_d], axis=0) + \
             0.50 * np.mean([m.predict(t_X, num_threads=4) for m in models_e], axis=0)

    BLOCK = {'tanween_order', 'hamza_add', 'ta_marbuta', 'hamza_swap'}
    extra_models = [p9, v5, t2281]
    adj = t_pred.copy()
    for idx, (di, s, e, cand, orig) in enumerate(t_kept):
        cat = edit_category(orig, cand)
        if cat in BLOCK:
            adj[idx] = -99.0
            continue
        if adj[idx] < 0.02:
            continue
        if cat == 'hamza_drop':
            adj[idx] -= 0.10
        elif cat == 'diacritic_tatweel':
            adj[idx] -= 0.06
        elif cat == 'latin_fix':
            adj[idx] += 0.22
        c_str, o_str = cand.strip(), orig.strip()
        if len(c_str) >= 2 and len(o_str) >= 2:
            ctx_l = anchor_clean[di][max(0, s-14):s]
            ctx_r = anchor_clean[di][e:min(len(anchor_clean[di]), e+14)]
            lw = ctx_l.split()[-1] + ' ' if ctx_l.split() else ''
            rw = ' ' + ctx_r.split()[0] if ctx_r.split() else ''
            sup_c = sum((lw + c_str + rw) in m[di] for m in extra_models)
            sup_o = sum((lw + o_str + rw) in m[di] for m in extra_models)
            adj[idx] += 0.04 * (sup_c - sup_o)

    # Save at sweet-spot precision threshold 0.19!
    out_docs, n_ap = apply_non_overlapping_edits(anchor_clean, t_kept, adj, threshold=0.19)
    out_docs = [to_indic(s) for s in out_docs]
    save('v19_phon_team', out_docs)

    v_prev = load('v19_team_prec')
    d_t = sum(L.distance(a, b) for a, b in zip(t2156, out_docs))
    d_p = sum(L.distance(a, b) for a, b in zip(v_prev, out_docs))
    print(f"\nSaved v19_phon_team.csv | applied={n_ap} spans | dist_to_team2156={d_t:,} ({100*d_t/sum(len(x) for x in t2156):.3f}%) | dist_to_v19_team_prec={d_p:,}")

    # Print top 25 edits & check if 'عم، -> ابني،' false positives were eliminated!
    c = Counter()
    for x, y in zip(t2156, out_docs):
        u, v = x.split(), y.split()
        for op, i1, i2, j1, j2 in L.opcodes(u, v):
            if op != 'equal' and i2 - i1 <= 2 and j2 - j1 <= 2:
                c[(' '.join(u[i1:i2]), ' '.join(v[j1:j2]))] += 1
    print("Top 25 edits team2156 -> v19_phon_team:")
    for (a, b), n in c.most_common(25):
        print(f"  {n:4d} | {a} -> {b}")
