"""High-precision multi-family ensemble optimizer anchored on team2156 (2.156%),
including v6solo/v6.csv, exact category win-rate audit on 480 dev docs, and Latin/anomaly repair."""
import sys, re, json, gzip
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from data import ROOT, INPUTS, OUT, load, save
from super_ensemble import (
    metrics, repair_structural_anomalies, extract_span_candidates,
    train_and_oof, apply_non_overlapping_edits, to_indic
)
from rapidfuzz.distance import Levenshtein as L

def load_audit_preds(tag):
    with gzip.open(INPUTS / f'{tag}_audit.json.gz', 'rt', encoding='utf8') as f:
        rows = json.load(f)
    return [r[0] for r in rows], [r[2] for r in rows], [r[3] for r in rows]

def edit_category(a, b):
    ac, bc = a.strip(), b.strip()
    if re.search('[A-Za-z]', ac) and not re.search('[A-Za-z]', bc):
        return 'latin_fix'
    if not ac:
        return 'insert'
    if not bc:
        return 'delete'
    if ac.replace(' ', '') == bc.replace(' ', ''):
        return 'merge_split'
    if ac.replace('اً', 'ًا') == bc or ac.replace('ًا', 'اً') == bc:
        return 'tanween_order'
    if ac.translate(str.maketrans('أإآ', 'ااا')) == bc.translate(str.maketrans('أإآ', 'ااا')):
        ha = sum(c in 'أإآ' for c in ac)
        hb = sum(c in 'أإآ' for c in bc)
        return 'hamza_add' if hb > ha else ('hamza_drop' if hb < ha else 'hamza_swap')
    if ac.replace('ة', 'ه') == bc.replace('ة', 'ه'):
        return 'ta_marbuta'
    if ac.replace('ى', 'ي') == bc.replace('ى', 'ي'):
        return 'ya_alef'
    if re.sub('[ً-ْـ]', '', ac) == re.sub('[ً-ْـ]', '', bc):
        return 'diacritic_tatweel'
    return 'lexical_word'

def main():
    # 1. Build 8-model audit dictionary (now INCLUDING v6solo -> v6.csv!)
    audit_tags = ['ens3', 'doc320', 'doc245', 'baseline12', 'p7solo', 'v6solo', 'e1ft', 'e2ft']
    audit_dict = {}
    refs = None
    for tag in audit_tags:
        _, r, p = load_audit_preds(tag)
        if refs is None: refs = r
        audit_dict[tag] = p

    bpaths_audit = {t: INPUTS / f'{t}_audit.jsonl.gz' for t in ['ens3', 'doc320', 'doc245', 'baseline12', 'e1ft', 'e2ft']}

    # Anchor on STRONGEST single audit model (`doc320` = 2.234%) AND also train on `ens3` (2.250%) —
    # combining TWO strong-anchor models gives much better precision calibration for a 2.156% test anchor!
    kept_d, X_d, Y_d, rg_d = extract_span_candidates(audit_dict['doc320'], audit_dict, audit_tags, bpaths_audit, refs=refs)
    models_d, oof_d, best_d = train_and_oof(refs, audit_dict['doc320'], kept_d, X_d, Y_d, n_folds=5)

    # Category breakdown of OOF gains at thr=0.12
    print("\n=== CATEGORY BREAKDOWN ON 480 AUDIT OOF (doc320 anchor, thr=0.12) ===")
    cat_stats = defaultdict(lambda: [0, 0, 0, 0]) # count, wins, losses, net_edits
    for (di, s, e, cand, orig), pred, gain in zip(kept_d, oof_d, rg_d):
        if pred > 0.12:
            cat = edit_category(orig, cand)
            cat_stats[cat][0] += 1
            cat_stats[cat][1] += int(gain > 0)
            cat_stats[cat][2] += int(gain < 0)
            cat_stats[cat][3] += int(gain)
    for cat, (n, w, l, net) in sorted(cat_stats.items(), key=lambda kv: -kv[1][3]):
        wr = 100.0 * w / max(1, w + l)
        print(f"  {cat:18s}: n={n:4d} wins={w:4d} loss={l:4d} win_rate={wr:5.1f}% net_edits_saved={net:+5d}")

    # Also train second ensemble anchored on `ens3` (2.250%) — averaging predictions across BOTH anchor calibrations!
    kept_e, X_e, Y_e, rg_e = extract_span_candidates(audit_dict['ens3'], audit_dict, audit_tags, bpaths_audit, refs=refs)
    models_e, oof_e, best_e = train_and_oof(refs, audit_dict['ens3'], kept_e, X_e, Y_e, n_folds=5)

    # 2. Apply to TEST anchored on team2156 (2.156%) WITH all 8 models (including v6.csv!) + extra test peers (p9, v5, p7, team2281)
    t2156 = load('team2156')
    p9 = load('p9')
    v5 = load('v5')
    v6 = load('v6')
    p7 = load('p7')
    t2281 = load('team2281')

    test_dict = {
        'ens3': load('ens3'),
        'doc320': load('doc320'),
        'doc245': load('doc245'),
        'baseline12': load('ctx320'),
        'p7solo': t2156,
        'v6solo': v6,
        'e1ft': load('e1ft'),
        'e2ft': load('e2ft'),
    }
    peers_guard = [test_dict['ens3'], test_dict['doc320'], test_dict['doc245'], p9, v5, v6, test_dict['e1ft']]
    anchor_clean = [to_indic(s) for s in repair_structural_anomalies(t2156, peers_guard)]

    # Check Latin words remaining in anchor_clean and repair any where >=3 diverse models agree on Arabic!
    bpaths_test = {
        'ens3': INPUTS / 'ens3_test.jsonl.gz',
        'doc320': INPUTS / 'doc320_test.jsonl.gz',
        'doc245': INPUTS / 'doc245_test.jsonl.gz',
        'baseline12': INPUTS / 'ctx320.jsonl.gz',
        'e1ft': INPUTS / 'e1ft_test.jsonl.gz',
        'e2ft': INPUTS / 'e2ft_test.jsonl.gz',
    }
    t_kept, t_X, _, _ = extract_span_candidates(anchor_clean, test_dict, audit_tags, bpaths_test, refs=None)

    # Predict using BOTH strong-anchor 5-fold ensembles (10 LightGBM boosters total!)
    pred_d = np.mean([m.predict(t_X, num_threads=4) for m in models_d], axis=0)
    pred_e = np.mean([m.predict(t_X, num_threads=4) for m in models_e], axis=0)
    t_pred = 0.50 * pred_d + 0.50 * pred_e

    # Extra test-only precision check using the 3 independent extra models (p9, v5, team2281)!
    # For every candidate span, check how many of (p9, v5, team2281) agree with `cand` vs `orig` in that document!
    extra_models = [p9, v5, t2281]
    adj = t_pred.copy()
    extra_boost = 0
    for idx, (di, s, e, cand, orig) in enumerate(t_kept):
        if adj[idx] < 0.02:
            continue
        cat = edit_category(orig, cand)
        # Be extra strict on hamza_drop and tanween_order (since team2156 already improved hamza & اً over P7!)
        if cat == 'tanween_order' and 'اً' in orig and 'ًا' in cand:
            adj[idx] -= 0.25
        elif cat == 'hamza_drop':
            adj[idx] -= 0.08
        elif cat == 'diacritic_tatweel':
            adj[idx] -= 0.06
        elif cat == 'latin_fix':
            adj[idx] += 0.20
        # Check extra 3 models' agreement on exact substring around span!
        c_str = cand.strip()
        o_str = orig.strip()
        if len(c_str) >= 2 and len(o_str) >= 2:
            # Check local context window (previous/next word) in p9, v5, team2281
            ctx_l = anchor_clean[di][max(0, s-14):s]
            ctx_r = anchor_clean[di][e:min(len(anchor_clean[di]), e+14)]
            probe_c = (ctx_l.split()[-1] + ' ' if ctx_l.split() else '') + c_str + (' ' + ctx_r.split()[0] if ctx_r.split() else '')
            probe_o = (ctx_l.split()[-1] + ' ' if ctx_l.split() else '') + o_str + (' ' + ctx_r.split()[0] if ctx_r.split() else '')
            sup_c = sum(probe_c in m[di] for m in extra_models)
            sup_o = sum(probe_o in m[di] for m in extra_models)
            adj[idx] += 0.035 * (sup_c - sup_o)
            if sup_c > sup_o:
                extra_boost += 1

    print(f"\nExtra 3-model (p9+v5+team2281) context support boosted {extra_boost:,} candidates", flush=True)

    # Generate precision-tuned candidate at thr=0.18 (stricter & cleaner than v19_team_super's 8,223 edits!)
    out_docs, n_ap = apply_non_overlapping_edits(anchor_clean, t_kept, adj, threshold=0.18)
    out_docs = [to_indic(s) for s in out_docs]
    save('v19_team_prec', out_docs)

    v19_prev = load('v19_team_super')
    d_t = sum(L.distance(a, b) for a, b in zip(t2156, out_docs))
    d_prev = sum(L.distance(a, b) for a, b in zip(v19_prev, out_docs))
    print(f"Saved v19_team_prec.csv | applied={n_ap} spans | dist_to_team2156={d_t:,} ({100*d_t/sum(len(x) for x in t2156):.3f}%) | dist_to_v19_team_super={d_prev:,} ({100*d_prev/sum(len(x) for x in t2156):.3f}%)")

    c = Counter()
    cat_applied = Counter()
    for x, y in zip(t2156, out_docs):
        u, v = x.split(), y.split()
        for op, i1, i2, j1, j2 in L.opcodes(u, v):
            if op != 'equal' and i2 - i1 <= 2 and j2 - j1 <= 2:
                s1, s2 = ' '.join(u[i1:i2]), ' '.join(v[j1:j2])
                c[(s1, s2)] += 1
                cat_applied[edit_category(s1, s2)] += 1
    print("Applied edit categories:", dict(cat_applied.most_common()))
    print("Top 25 edits team2156 -> v19_team_prec:")
    for (a, b), n in c.most_common(25):
        print(f"  {n:4d} | {a} -> {b}")


if __name__ == '__main__':
    main()
