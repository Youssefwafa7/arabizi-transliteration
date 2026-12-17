"""
Ultra-fast (~90s) Tri-Neural Verified Champion Polish on top of v29_bayes_team (2.124%)!
1. Collects all non-orthographic candidate spans favored by weighted MBR across:
   v29_bayes (2.124), v24_bayes (2.126), v21_bayes (2.127), v23_surg (2.127),
   gf_v27 (2.128), quad_p2 (2.129), team_all45 (2.137), v28_ens650 (2.1896 audit),
   v27_650 (2.1765 audit), v25_650 (2.3136 E1+CTC), v30_mbr2 (2.256 Paragraph-LM)!
2. Scores every candidate span directly with ALL THREE neural verifiers:
   - LM2 (25M Phase-2 Causal LM, PPL 49.39)
   - 74.4M Reverse Ar->Fr Conformer
   - E2_clean_phase2 (Char->BPE2k + CTC, w_ctc=0.45, Latin-gated)
3. Accepts ONLY edits verified by BOTH consensus MBR AND Tri-Neural log-likelihood improvement!
"""
import sys
import time
from collections import defaultdict
import numpy as np

from rapidfuzz.distance import Levenshtein as L
from data import load, save
from super_ensemble import to_indic, apply_non_overlapping_edits
from build_v19_prec import edit_category
from reverse_scorer import load_reverse_model, score_spans_reverse_conformer
from phase2_scorers import load_lm_phase2, score_spans_lm_phase2, load_conformer_any, score_spans_forward_ctc

BLOCK = {"tanween_order", "hamza_add", "ta_marbuta", "hamza_swap"}


def word_span_to_char_span(text: str, words: list, i1: int, i2: int):
    # Map word slice [i1:i2] to exact char offsets in space-joined text
    cur = 0
    s_char = e_char = None
    for idx, w in enumerate(words):
        if idx == i1:
            s_char = cur
        cur += len(w)
        if idx == i2 - 1:
            e_char = cur
            break
        cur += 1
    if i1 == i2:
        if i1 == 0:
            return 0, 0
        # Insertion point after word i1-1
        pos = sum(len(w) + 1 for w in words[:i1]) - 1
        return pos, pos
    return s_char, e_char


def main():
    t0 = time.time()
    fr_test = load("test")
    v29  = load("v29_bayes_team")
    v24  = load("v24_bayes_team")
    v21  = load("v21_bayes_prec")
    surg = load("v23_surgical_bayes")
    gf   = load("grand_finale_team_full")
    q2   = load("v23_quad_p2_full")
    a45  = load("team_all45_2137")
    v28  = load("v28_ens650")
    v27  = load("v27_650")
    v25  = load("v25_650")
    v30  = load("v30_mbr2")

    # Normalize v29 whitespace once so word offsets map 1:1 to char offsets
    base = [" ".join(s.split()) for s in v29]

    voters = [
        (v29, 2.0), (v24, 1.3), (v21, 1.2), (surg, 1.2),
        (gf, 1.6), (q2, 1.2), (a45, 1.3),
        (v28, 1.4), (v27, 1.2), (v30, 1.1), (v25, 0.9),
    ]
    total_w = sum(w for _, w in voters)

    kept = []
    mbr_margins = []
    new_wave_votes = []

    for i, a in enumerate(base):
        aw = a.split()
        span_votes = defaultdict(lambda: defaultdict(float))
        for v_docs, wt in voters:
            bw = v_docs[i].split()
            for op, i1, i2, j1, j2 in L.opcodes(aw, bw):
                if op == "equal":
                    continue
                if (i2 - i1) > 4 or (j2 - j1) > 4 or i1 == i2:
                    continue
                cand = " ".join(bw[j1:j2])
                if not cand:
                    continue
                span_votes[(i1, i2)][cand] += wt

        for (i1, i2), cdict in span_votes.items():
            orig = " ".join(aw[i1:i2])
            used_w = sum(cdict.values())
            orig_w = max(0.0, total_w - used_w)
            cdict_full = dict(cdict)
            cdict_full[orig] = cdict_full.get(orig, 0.0) + orig_w
            cands = list(cdict_full.keys())
            if len(cands) < 2:
                continue
            risks = {c: sum(wt * L.distance(c, other) for other, wt in cdict_full.items()) for c in cands}
            best_c = min(cands, key=lambda c: (risks[c], c != orig))
            if best_c == orig:
                continue
            cat = edit_category(orig, best_c)
            if cat in BLOCK:
                continue
            gain = (risks[orig] - risks[best_c]) / (total_w * max(1, L.distance(orig, best_c)))
            if gain < 0.02:
                continue
            s_c, e_c = word_span_to_char_span(a, aw, i1, i2)
            if s_c is None or e_c is None or a[s_c:e_c] != orig:
                continue
            # Count how many of the 4 brand-new Wave 3/4 models (V28, V27, V25, V30) support best_c!
            lw = (aw[i1 - 1] + " ") if i1 > 0 else ""
            rw = (" " + aw[i2]) if i2 < len(aw) else ""
            pat_c = lw + best_c + rw
            nw = sum(1 for vm in (v28, v27, v25, v30) if pat_c in vm[i])
            kept.append((i, s_c, e_c, best_c, orig))
            mbr_margins.append(gain)
            new_wave_votes.append(nw)

    print(f"Collected {len(kept):,} MBR-favored candidate spans in {time.time()-t0:.1f}s (scoring with LM2 + 74M Rev + E2p2...)", flush=True)
    lm2, lm2_tok = load_lm_phase2()
    rev1, rev1_ar, rev1_fr = load_reverse_model()
    e2p2, e2p2_proc, _ = load_conformer_any("best_E2_clean_phase2.pt")

    f_lm2 = score_spans_lm_phase2(lm2, lm2_tok, base, kept)
    f_rev1 = score_spans_reverse_conformer(rev1, rev1_ar, rev1_fr, fr_test, base, kept)
    f_e2p2 = score_spans_forward_ctc(e2p2, e2p2_proc, fr_test, base, kept, w_ctc=0.45, gate_latin=True, label="E2p2(Char+CTC)")

    # Exact verified delta columns: positive = candidate has HIGHER log-prob than orig!
    s_lm = f_lm2[:, 2]
    s_rv = f_rev1[:, 2]
    s_e2 = f_e2p2[:, 5]
    print(f"DELTA medians -> LM2_sum: {np.median(s_lm):+.3f} ({100*(s_lm>0).mean():.1f}% >0) | "
          f"Rev74_sum: {np.median(s_rv):+.3f} ({100*(s_rv>0).mean():.1f}% >0) | "
          f"E2p2_joint: {np.median(s_e2):+.3f} ({100*(s_e2>0).mean():.1f}% >0)", flush=True)

    mbr_arr = np.asarray(mbr_margins, dtype=np.float32)
    nw_arr = np.asarray(new_wave_votes, dtype=np.float32)

    # Combined Tri-Neural + MBR verification score!
    neural_votes = (s_lm > 0.0).astype(np.float32) + (s_rv > 0.0).astype(np.float32) + (s_e2 > 0.0).astype(np.float32)
    score_strict = np.where((neural_votes >= 2) & ((s_lm + 0.6 * s_rv) > 0.35), mbr_arr + 0.04 * nw_arr + 0.02 * np.clip(s_lm, -3, 5) + 0.02 * np.clip(s_rv, -3, 5), -99.0)
    score_ultra  = np.where((neural_votes == 3) & ((s_lm + 0.6 * s_rv) > 0.50) & (nw_arr >= 2), mbr_arr + 0.05 * nw_arr, -99.0)
    score_any3   = np.where((neural_votes == 3) & (s_lm > 0.15) & (s_rv > 0.10), mbr_arr + 0.05 * nw_arr, -99.0)

    for tag, sc, thr in [
        ("trineural_champ_ultra", score_ultra, 0.05),
        ("trineural_champ_3of3", score_any3, 0.04),
        ("trineural_champ_strict", score_strict, 0.08),
    ]:
        out_docs, n_ap = apply_non_overlapping_edits(base, kept, sc, threshold=thr)
        out_docs = [to_indic(s).replace("%", "٪").replace("…", "...") for s in out_docs]
        save(tag, out_docs)
        d = sum(L.distance(a, b) for a, b in zip(base, out_docs))
        print(f"SAVED {tag}.csv | applied={n_ap} spans ({d} chars from v29_2124)", flush=True)


if __name__ == "__main__":
    main()
