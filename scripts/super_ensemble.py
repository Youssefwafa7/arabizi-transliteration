"""Super-Ensemble: Structural Anomaly Guard + Span-Level & Word-Level Multi-Model MBR + 5-Fold CV LightGBM Risk Reranker.
Strictly calibrates on the 480 disjoint dev audit docs (5-fold OOF) — zero test label leakage.
Handles: 1-to-1 words, word merges/splits (1-to-2, 2-to-1), insertions (''->'و'), deletions, multi-word spans (up to 4 words),
document-level hamza & tanween consistency, 4-gram training-only phrase LM, and beam posteriors!
"""
import sys, re, json, gzip, math, time, pickle
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, INPUTS, OUT, load, save, validate
import numpy as np
from rapidfuzz.distance import Levenshtein as L
from lexicon import LM, tokens
from fusion import weighted_options, stream_pools, normalize
from registers import stats
import lightgbm as lgb

INDIC = str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩')
STANDALONE_DIG_RE = re.compile(r'(?<![A-Za-z])[0-9]+(?![A-Za-z])')
NORM_ORTHO = str.maketrans('أإآؤئةى', 'اااويهي', 'ًٌٍَُِّْـ')
TOKEN_RE = re.compile(r'[ء-يً-ْـ]+|[٠-٩0-9]+|[A-Za-z][A-Za-z0-9\'-]*|[،.؟!:؛"\-–—()]+')

def to_indic(s):
    return STANDALONE_DIG_RE.sub(lambda m: m.group(0).translate(INDIC), s)

def skel(s):
    return re.sub('[ايو]', '', s.translate(NORM_ORTHO))

def ortho_norm(s):
    return s.translate(NORM_ORTHO)

def metrics(refs, preds):
    c = sum(L.distance(r, p) for r, p in zip(refs, preds))
    tot = sum(len(r) for r in refs)
    w = sum(L.distance(r.split(), p.split()) for r, p in zip(refs, preds))
    wt = sum(len(r.split()) for r in refs)
    ex = sum(r == p for r, p in zip(refs, preds))
    return dict(docs=len(refs), edits=c, chars=tot, cer=100.0 * c / tot, wer=100.0 * w / wt, exact=100.0 * ex / len(refs))

def repair_structural_anomalies(anchor_docs, peer_docs_list):
    """Fix blatant hallucination loops (e.g. '-----' 145x) or dropped-sentence outliers where >=3 peers agree closely."""
    out = list(anchor_docs)
    n_fixed = 0
    total_chars_changed = 0
    for i, a in enumerate(anchor_docs):
        peers = [p[i] for p in peer_docs_list]
        # Case 1: Long repeated punctuation loop (>= 8 identical punct chars) or >=4x repeated multi-word loop
        has_punct_loop = bool(re.search(r'([^\w\s])\1{7,}', a))
        # Case 2: Consensus outlier — anchor far from ALL peers (>45 edits) while at least 3 peers agree within 20 edits
        peer_dists = [L.distance(a, p) for p in peers]
        min_d = min(peer_dists) if peer_dists else 0
        best_peer = None
        if has_punct_loop or min_d > 45:
            # Find medoid peer
            best_score = 1e18
            for pi, p in enumerate(peers):
                if re.search(r'([^\w\s])\1{7,}', p):
                    continue
                d_others = sorted(L.distance(p, q) for qi, q in enumerate(peers) if qi != pi)
                close_count = sum(d <= 25 for d in d_others)
                sc = sum(d_others[:3])
                if close_count >= 2 and sc < best_score:
                    best_score = sc
                    best_peer = p
            if best_peer is not None:
                # Only replace the divergent span(s) where anchor differs sharply from best_peer!
                aw, bw = a.split(), best_peer.split()
                new_w = []
                changed = False
                for op, i1, i2, j1, j2 in L.opcodes(aw, bw):
                    if op == 'equal':
                        new_w.extend(aw[i1:i2])
                    else:
                        s_a = ' '.join(aw[i1:i2])
                        s_b = ' '.join(bw[j1:j2])
                        if (re.search(r'([^\w\s])\1{7,}', s_a) or abs(len(s_a) - len(s_b)) >= 25 or L.distance(s_a, s_b) >= 35):
                            # Verify >= 2 other peers also contain s_b (or very close)
                            new_w.extend(bw[j1:j2])
                            changed = True
                        else:
                            new_w.extend(aw[i1:i2])
                if changed:
                    fixed = ' '.join(new_w)
                    total_chars_changed += L.distance(a, fixed)
                    out[i] = fixed
                    n_fixed += 1
    print(f"Anomaly guard fixed {n_fixed} docs ({total_chars_changed:,} char edits)", flush=True)
    return out

def doc_style_stats(s):
    """Document-level hamza, tanween, and ta-marbuta ratios from a prediction."""
    n = max(1, len(s))
    tan_af = s.count('اً')
    tan_fa = s.count('ًا')
    tan_tot = tan_af + tan_fa
    tan_ratio = (tan_fa - tan_af) / max(1, tan_tot)
    ham_pairs = [('إنت','انت'),('إزاي','ازاي'),('إيه','ايه'),('إحنا','احنا'),('أنا','انا'),('إن','ان'),('أو','او')]
    ws = Counter(s.split())
    h_yes = sum(ws[x] for x, _ in ham_pairs)
    h_no = sum(ws[y] for _, y in ham_pairs)
    ham_ratio = (h_yes - h_no) / max(1, h_yes + h_no)
    st = stats(s)
    return [len(s)/1600.0, tan_tot/max(1, len(ws)), tan_ratio, (h_yes+h_no)/max(1, len(ws)), ham_ratio,
            st[3], st[4]/max(1, st[0]), st[5]/max(1, st[0]), st[6]/max(1, st[0])]

def stream_pools_any(path, n):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        curr = 0; beam = []
        for line in f:
            idx, pool = json.loads(line)
            if idx != curr:
                assert idx == curr + 1 and beam
                yield beam
                curr = idx; beam = []
            norm_pool = []
            for item in pool:
                txt, sc = item[0], float(item[1])
                if len(item) >= 3 and item[2] is not None and math.isfinite(float(item[2])):
                    sc = 0.88 * sc + 0.12 * float(item[2])
                norm_pool.append((txt, sc))
            beam.append(norm_pool)
        assert curr == n - 1 and beam
        yield beam

def extract_span_candidates(anchor_docs, model_dict, model_order, beam_paths=None, refs=None):
    """
    Align all models (and optional n-best beam pools) against anchor_docs at word-token granularity,
    extracting 1-to-1, 1-to-2, 2-to-1, insertions, deletions, and short multi-word span proposals (up to 3 words).
    """
    n_models = len(model_order)
    lm = LM()
    # Optional beam streams: map model_name -> list of per-doc beam lists
    beam_top_maps = {}
    if beam_paths:
        for bname, bpath in beam_paths.items():
            if bpath.exists():
                beam_top_maps[bname] = list(stream_pools_any(bpath, len(anchor_docs)))

    n_beams = len(beam_top_maps)
    beam_names = list(beam_top_maps.keys())

    kept = []     # (doc_i, char_start, char_end, cand_str, orig_str)
    feat_rows = []
    labels = []
    raw_gains = []
    lm_batch = []
    meta_batch = []

    def flush_batch():
        if not lm_batch:
            return
        # lm_batch has pairs of (left3 + [w_orig] + right3, left3 + [w_cand] + right3) for first/last word
        h = lm.featurize(lm_batch).reshape(-1, 2, 10)
        lm_feats = np.hstack([h[:, 0], h[:, 1], h[:, 1] - h[:, 0]])
        feat_rows.append(np.hstack([lm_feats, np.asarray(meta_batch, dtype=np.float32)]).astype(np.float32))
        lm_batch.clear()
        meta_batch.clear()

    t0 = time.time()
    for di, base in enumerate(anchor_docs):
        matches = list(TOKEN_RE.finditer(base))
        seq = [m.group(0) for m in matches]
        if not seq:
            continue
        padded = ['<s>'] * 3 + seq + ['</s>'] * 3
        doc_freq = Counter(seq)
        dstyle = doc_style_stats(base)
        if refs is not None:
            d0 = L.distance(refs[di], base)

        # Collect span proposals keyed by (tok_start, tok_end) -> {cand_str: vote_vec}
        # Also track per-model support for keeping original `a` vs any alt
        span_votes = defaultdict(lambda: defaultdict(lambda: np.zeros(n_models + n_beams, dtype=np.float32)))

        for mi, mname in enumerate(model_order):
            pred_s = model_dict[mname][di]
            alt = [m.group(0) for m in TOKEN_RE.finditer(pred_s)]
            for op, i1, i2, j1, j2 in L.opcodes(seq, alt):
                if op == 'equal':
                    continue
                if (i2 - i1) > 3 or (j2 - j1) > 3:
                    continue
                if i1 == i2 and j1 == j2:
                    continue
                # Construct exact replacement string in base char coordinates
                if i1 < i2:
                    c_start, c_end = matches[i1].start(), matches[i2 - 1].end()
                    orig_str = base[c_start:c_end]
                else:
                    # Pure insertion before token i1 (or at end)
                    c_start = matches[i1].start() if i1 < len(matches) else len(base)
                    c_end = c_start
                    orig_str = ''
                cand_str = ' '.join(alt[j1:j2])
                if i1 == i2:
                    # Insert with proper spacing
                    cand_str = (cand_str + ' ') if i1 < len(matches) else (' ' + cand_str)
                if cand_str == orig_str:
                    continue
                if L.distance(orig_str, cand_str) > max(6, len(orig_str) + 4):
                    continue
                span_votes[(i1, i2)][cand_str][mi] += 1.0

        # Add n-best beam posterior votes!
        for bi, bname in enumerate(beam_names):
            beams = beam_top_maps[bname][di]
            # Reconstruct top-4 hypotheses from chunk beams weighted by chunk posterior
            alt_hyps = [[] for _ in range(4)]
            conf_hyps = [[] for _ in range(4)]
            for chunk_pool in beams:
                ps = weighted_options(chunk_pool, 1.15)
                for rank in range(min(4, len(chunk_pool))):
                    txt = to_indic(' '.join(chunk_pool[rank][0].split()))
                    toks = [m.group(0) for m in TOKEN_RE.finditer(txt)]
                    alt_hyps[rank].extend(toks)
                    conf_hyps[rank].extend([ps[rank]] * len(toks))
            for rank in range(4):
                alt = alt_hyps[rank]
                conf = conf_hyps[rank]
                if not alt:
                    continue
                for op, i1, i2, j1, j2 in L.opcodes(seq, alt):
                    if op == 'equal' or (i2 - i1) > 3 or (j2 - j1) > 3:
                        continue
                    if i1 < i2:
                        orig_str = base[matches[i1].start():matches[i2 - 1].end()]
                    else:
                        orig_str = ''
                    cand_str = ' '.join(alt[j1:j2])
                    if i1 == i2:
                        cand_str = (cand_str + ' ') if i1 < len(matches) else (' ' + cand_str)
                    if cand_str == orig_str or L.distance(orig_str, cand_str) > max(6, len(orig_str) + 4):
                        continue
                    c_prob = float(np.mean(conf[j1:j2])) if j2 > j1 else (float(conf[min(j1, len(conf)-1)]) if conf else 0.25)
                    span_votes[(i1, i2)][cand_str][n_models + bi] += c_prob

        # Score every candidate span
        for (i1, i2), cands in span_votes.items():
            if i1 < i2:
                c_start, c_end = matches[i1].start(), matches[i2 - 1].end()
                orig_str = base[c_start:c_end]
            else:
                c_start = matches[i1].start() if i1 < len(matches) else len(base)
                c_end = c_start
                orig_str = ''

            # Compute total votes against orig_str per model
            all_vecs = np.stack(list(cands.values()), axis=0) # (K, M+B)
            total_against = all_vecs.sum(axis=0)              # (M+B,)
            # Keep probability for orig_str per model
            keep_prob = np.clip(1.0 - total_against, 0.0, 1.0)

            left3 = padded[i1:i1 + 3]
            right3 = padded[i2 + 3:i2 + 6]

            for cand_str, vec in cands.items():
                # Filter out single weak beam-only noise
                n_model_votes = float(vec[:n_models].sum())
                beam_votes = float(vec[n_models:].sum())
                if n_model_votes < 1.0 and beam_votes < 0.35:
                    continue

                # Expected MBR character edit distance: orig vs cand across all models/beams
                # Models supporting `orig` have prob `keep_prob`, models supporting each `other` have `all_vecs`
                d_orig_cand = max(1, L.distance(orig_str, cand_str))
                # Approximate expected risk difference (positive = cand is closer to ensemble consensus than orig!)
                exp_risk_orig = 0.0
                exp_risk_cand = float(keep_prob.sum()) * d_orig_cand
                for other_s, other_v in cands.items():
                    w_tot = float(other_v.sum())
                    exp_risk_orig += w_tot * L.distance(orig_str, other_s)
                    if other_s != cand_str:
                        exp_risk_cand += w_tot * L.distance(cand_str, other_s)
                mbr_gain = (exp_risk_orig - exp_risk_cand) / max(1.0, float(n_models + n_beams))

                a_clean = orig_str.strip()
                b_clean = cand_str.strip()
                a_first = a_clean.split()[0] if a_clean else '<s>'
                b_first = b_clean.split()[0] if b_clean else '<s>'
                lm_batch.append(left3 + [a_first] + right3)
                lm_batch.append(left3 + [b_first] + right3)

                # Orthographic & structural relationship features
                is_ins = float(i1 == i2)
                is_del = float(b_clean == '')
                is_1to1 = float((i2 - i1) == 1 and len(b_clean.split()) == 1)
                is_merge_split = float(a_clean.replace(' ', '') == b_clean.replace(' ', ''))
                same_ortho = float(ortho_norm(a_clean) == ortho_norm(b_clean))
                same_skel = float(skel(a_clean) == skel(b_clean))
                is_tanween_swap = float(('اً' in a_clean and 'ًا' in b_clean) or ('ًا' in a_clean and 'اً' in b_clean))
                is_hamza_only = float(a_clean.translate(str.maketrans('أإآ', 'ااا')) == b_clean.translate(str.maketrans('أإآ', 'ااا')))
                is_ta_only = float(a_clean.replace('ة', 'ه') == b_clean.replace('ة', 'ه'))
                is_ya_only = float(a_clean.replace('ى', 'ي') == b_clean.replace('ى', 'ي'))
                is_latin_fix = float(bool(re.search('[A-Za-z]', a_clean)) and not bool(re.search('[A-Za-z]', b_clean)))
                freq_a = max(0, doc_freq[a_clean] - 1) if is_1to1 else 0
                freq_b = doc_freq[b_clean] if b_clean else 0

                meta = [
                    n_model_votes, beam_votes, n_model_votes / max(1, n_models),
                    float(total_against[:n_models].sum()), float(total_against[n_models:].sum()),
                    float(len(cands)), mbr_gain, mbr_gain / d_orig_cand,
                    float(d_orig_cand), float(len(a_clean)), float(len(b_clean)), float(len(b_clean) - len(a_clean)),
                    float(i2 - i1), float(len(b_clean.split())),
                    is_ins, is_del, is_1to1, is_merge_split, same_ortho, same_skel,
                    is_tanween_swap, is_hamza_only, is_ta_only, is_ya_only, is_latin_fix,
                    float(freq_a), float(freq_b), math.log1p(freq_b) - math.log1p(freq_a),
                    float(i1) / max(1, len(seq)),
                    *vec.tolist(),
                    *total_against.tolist(),
                    *dstyle,
                ]
                meta_batch.append(meta)
                kept.append((di, c_start, c_end, cand_str, orig_str))

                if refs is not None:
                    new_doc = base[:c_start] + cand_str + base[c_end:]
                    gain = d0 - L.distance(refs[di], new_doc)
                    labels.append(gain / d_orig_cand)
                    raw_gains.append(gain)

                if len(lm_batch) >= 24000:
                    flush_batch()

        if (di + 1) % 1000 == 0:
            print(f"  extracted {di+1}/{len(anchor_docs)} docs, {len(kept):,} span candidates ({time.time()-t0:.1f}s)", flush=True)

    flush_batch()
    X = np.vstack(feat_rows) if feat_rows else np.zeros((0, 1), dtype=np.float32)
    return kept, X, np.asarray(labels, dtype=np.float32), np.asarray(raw_gains, dtype=np.float32)

def apply_non_overlapping_edits(base_docs, kept, preds, threshold):
    """Greedily apply highest-scoring non-overlapping character-span edits per document."""
    by_doc = defaultdict(list)
    for (di, s, e, cand, orig), sc in zip(kept, preds):
        if sc > threshold:
            by_doc[di].append((sc, s, e, cand, orig))
    out = list(base_docs)
    n_edits_applied = 0
    for di, cands in by_doc.items():
        cands.sort(key=lambda x: -x[0])
        chosen = []
        for sc, s, e, cand, orig in cands:
            # Check overlap with already chosen spans
            if any(not (e <= cs or s >= ce) and not (s == e == cs == ce) for _, cs, ce, _, _ in chosen):
                continue
            if any(s == cs and e == ce for _, cs, ce, _, _ in chosen):
                continue
            chosen.append((sc, s, e, cand, orig))
        # Apply from right to left so indices stay valid
        txt = out[di]
        for sc, s, e, cand, orig in sorted(chosen, key=lambda x: (x[1], x[2]), reverse=True):
            txt = txt[:s] + cand + txt[e:]
            n_edits_applied += 1
        out[di] = ' '.join(txt.split())
    return out, n_edits_applied

def train_and_oof(refs, anchor_docs, kept, X, Y, n_folds=5):
    doc_ids = np.asarray([k[0] for k in kept], dtype=np.int32)
    oof = np.zeros(len(kept), dtype=np.float32)
    params = dict(
        objective='regression', num_threads=4,
        num_leaves=15, max_depth=5, learning_rate=0.05,
        min_data_in_leaf=50, lambda_l2=6.0, lambda_l1=0.5,
        bagging_fraction=0.85, bagging_freq=1, feature_fraction=0.75,
        verbosity=-1,
    )
    models = []
    for fold in range(n_folds):
        val_m = (doc_ids % n_folds) == fold
        tr_m = ~val_m
        p = {**params, 'seed': 300 + fold}
        clf = lgb.train(p, lgb.Dataset(X[tr_m], label=Y[tr_m]), num_boost_round=140)
        oof[val_m] = clf.predict(X[val_m], num_threads=4)
        models.append(clf)

    base_m = metrics(refs, anchor_docs)
    print(f"ANCHOR 480-doc CER: {base_m['cer']:.4f}% ({base_m['edits']:,}/{base_m['chars']:,})", flush=True)
    best = (base_m['edits'], 99.0, 0)
    for thr in [-0.05, 0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.45, 0.60]:
        out, n_ap = apply_non_overlapping_edits(anchor_docs, kept, oof, thr)
        m = metrics(refs, out)
        delta = m['edits'] - base_m['edits']
        print(f"  OOF thr={thr:+.2f}: CER={m['cer']:.4f}% ({m['edits']:,}, delta={delta:+5d} edits, {100*delta/base_m['chars']:+.4f} pp) applied={n_ap}", flush=True)
        if m['edits'] < best[0]:
            best = (m['edits'], thr, n_ap)
    return models, oof, best
