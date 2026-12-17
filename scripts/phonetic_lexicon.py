"""Training-only Arabizi-to-Arabic phonetic skeleton aligner + conditional word lexicon P_train(Arabic | Franco).
Strictly built from _cache_train.parquet (train_ids only — zero dev/test leakage).
"""
import sys, re, time, pickle, math
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, CACHE
import numpy as np
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein as L

# Unified phonetic consonant alphabet shared between Franco-Arabic and Arabic script!
# Letters: a(vowel/alef), b, t(ت/ط/ث), g(ج/غ), 7(ح), 5(خ), d(د/ض/ذ/ظ), r, z, s(س/ص), $(ش), 3(ع), f, k(ك/ق/2), l, m, n, h(ه/ة), w, y
AR_PHON_MAP = str.maketrans({
    'أ': '2', 'إ': '2', 'آ': '2', 'ؤ': '2', 'ئ': '2', 'ء': '2', 'ا': 'a', 'ى': 'a',
    'ب': 'b', 'پ': 'b',
    'ت': 't', 'ط': 't', 'ث': 't',
    'ة': 'h', 'ه': 'h',
    'ج': 'g', 'چ': 'g',
    'ح': '7',
    'خ': '5',
    'د': 'd', 'ض': 'd', 'ذ': 'd', 'ظ': 'z',
    'ر': 'r',
    'ز': 'z',
    'س': 's', 'ص': 's',
    'ش': '$',
    'ع': '3',
    'غ': 'G',
    'ف': 'f', 'ڤ': 'f',
    'ق': 'q', 'ك': 'k',
    'ل': 'l',
    'م': 'm',
    'ن': 'n',
    'و': 'w',
    'ي': 'y',
})
AR_DIAC_RE = re.compile(r'[ً-ْـ]')

def ar_to_phon(w):
    w = AR_DIAC_RE.sub('', w)
    # Collapse leading ال to l for uniform matching with el/al/el-
    if w.startswith('ال') and len(w) > 3:
        w = 'l' + w[2:]
    p = w.translate(AR_PHON_MAP)
    # Remove short vowels 'a' except first char, collapse consecutive duplicates
    if len(p) > 1:
        p = p[0] + p[1:].replace('a', '')
    p = re.sub(r'(.)\1+', r'\1', p)
    return p

def fr_to_phon(w):
    s = w.lower().strip("-'\".,?!:;()")
    if not s:
        return ''
    # Normalize common Arabizi digraphs & prefixes
    if s.startswith(('el-', 'al-')):
        s = 'l' + s[3:]
    elif s.startswith(('el', 'al')) and len(s) > 4:
        s = 'l' + s[2:]
    s = s.replace("3'", 'G').replace("7'", '5').replace("2'", '2')
    s = s.replace('sh', '$').replace('ch', '$').replace('kh', '5').replace('gh', 'G')
    s = s.replace('th', 't').replace('dh', 'd').replace('ph', 'f')
    s = s.replace('ou', 'w').replace('oo', 'w').replace('ee', 'y').replace('ey', 'y').replace('ay', 'y')
    # Map single Latin letters to shared phonetic space
    out = []
    for ch in s:
        if ch in 'aeiou':
            if not out:
                out.append('a')
        elif ch in 'bp':
            out.append('b')
        elif ch in 't6':
            out.append('t')
        elif ch in 'gj':
            out.append('g')
        elif ch in 'fv':
            out.append('f')
        elif ch in 'ck':
            out.append('k')
        elif ch == 'q':
            out.append('q')
        elif ch == 'x':
            out.append('ks')
        elif ch in 'd':
            out.append('d')
        elif ch in 'z':
            out.append('z')
        elif ch in 's':
            out.append('s')
        elif ch in 'h':
            out.append('h')
        elif ch in 'w':
            out.append('w')
        elif ch in 'yi':
            out.append('y')
        elif ch in '235798G$rlmn':
            out.append('7' if ch == '7' else ('3' if ch == '3' else ('5' if ch == '5' else ('q' if ch == '8' or ch == '9' else ch))))
    p = ''.join(out)
    p = re.sub(r'(.)\1+', r'\1', p)
    return p

def phon_sim(fr_w, ar_w):
    """Normalized phonetic similarity in [0, 1] between a Franco word and an Arabic word."""
    pf, pa = fr_to_phon(fr_w), ar_to_phon(ar_w)
    if not pf or not pa:
        return 0.0
    # Treat q/k/2 and 7/h and G/g as soft equivalents (cost 0.5) by also checking coarse skeletons
    d = L.distance(pf, pa) / max(len(pf), len(pa))
    coarse = str.maketrans('q2G75', 'kkghk')
    d2 = L.distance(pf.translate(coarse), pa.translate(coarse)) / max(len(pf), len(pa))
    return 1.0 - (0.65 * d + 0.35 * d2)

def arabizi_clue_score(fr_w, ar_w):
    """Exact Arabizi consonant/numeral consistency score between Franco source word and Arabic candidate."""
    fl = fr_w.lower()
    score = 0.0
    # Strict Arabizi numeral cues
    if "3'" in fl or 'gh' in fl:
        score += 1.0 if 'غ' in ar_w else -1.0
    elif '3' in fl:
        score += 1.0 if 'ع' in ar_w else -1.0
    if "7'" in fl or '5' in fl or 'kh' in fl:
        score += 1.0 if 'خ' in ar_w else -1.0
    elif '7' in fl:
        score += 1.0 if 'ح' in ar_w else -1.0
    if '6' in fl:
        score += 1.0 if 'ط' in ar_w else -0.8
    if '2' in fl:
        score += 0.6 if any(c in ar_w for c in 'أإآؤئءق') else -0.6
    if 'sh' in fl or 'ch' in fl:
        score += 0.8 if 'ش' in ar_w else -0.8
    if '9' in fl:
        score += 0.8 if 'ص' in ar_w else -0.5
    # Final 't' vs 'a/h' distinction (e.g., sa7bt -> سحبت vs صاحبة!)
    fl_alpha = re.sub(r'[^a-z0-9]', '', fl)
    ar_clean = AR_DIAC_RE.sub('', ar_w)
    if fl_alpha and ar_clean:
        if fl_alpha.endswith('t') and not fl_alpha.endswith('et'):
            score += 0.4 if ar_clean.endswith(('ت', 'ط')) else (-0.3 if ar_clean.endswith(('ة', 'ه')) else 0.0)
        if fl_alpha.endswith(('a', 'ah', 'eh')):
            score += 0.25 if ar_clean.endswith(('ة', 'ه', 'ا', 'ى')) else 0.0
    return score

def align_doc_words(fr_text, ar_tokens):
    """Fast banded monotonic alignment mapping each Arabic token index -> best matching Franco word (or 2-word window)."""
    fr_toks = re.findall(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*", fr_text)
    nf, na = len(fr_toks), len(ar_tokens)
    if not nf or not na:
        return [''] * na
    # Banded linear-projection matching with phonetic similarity + local 2-word merge support (e.g. 'el gam3a' -> 'الجامعة')
    ar_phons = [ar_to_phon(w) for w in ar_tokens]
    fr_phons = [fr_to_phon(w) for w in fr_toks]
    ratio = nf / float(na)
    aligned = [''] * na
    # Greedy monotonic pointer with local search window [-8, +10]
    ptr = 0.0
    for i, (aw, ap) in enumerate(zip(ar_tokens, ar_phons)):
        if not ap:
            ptr += ratio
            continue
        est = int(round(0.5 * ptr + 0.5 * (i * ratio)))
        lo = max(0, est - 9)
        hi = min(nf, est + 11)
        best_sc = -1.0
        best_j = est
        best_str = fr_toks[min(nf - 1, max(0, est))]
        for j in range(lo, hi):
            # Single Franco token
            fp = fr_phons[j]
            if fp:
                d = 1.0 - L.distance(fp, ap) / max(len(fp), len(ap))
                sc = d - 0.015 * abs(j - est)
                if sc > best_sc:
                    best_sc = sc; best_j = j; best_str = fr_toks[j]
            # Merged 2-token Franco (e.g., 'el' + 'mokh' -> 'المخ', 'w' + 'bet7arak' -> 'وبتحرك')
            if j + 1 < nf and len(fr_toks[j]) <= 4:
                merged = fr_toks[j] + fr_toks[j + 1]
                fp2 = fr_to_phon(merged)
                if fp2:
                    d2 = 1.0 - L.distance(fp2, ap) / max(len(fp2), len(ap))
                    sc2 = d2 - 0.015 * abs(j - est) - 0.02
                    if sc2 > best_sc:
                        best_sc = sc2; best_j = j + 1; best_str = fr_toks[j] + ' ' + fr_toks[j + 1]
        aligned[i] = best_str
        ptr = best_j + 1.0 if best_sc > 0.35 else ptr + ratio
    return aligned

LEX_PATH = ROOT / 'fr_ar_lexicon.pkl'

def build_lexicon(max_docs=250000):
    """Build training-only conditional word lexicon P_train(ar | fr) from clean aligned training lines."""
    if LEX_PATH.exists():
        return pickle.loads(LEX_PATH.read_bytes())
    t0 = time.time()
    pf = pq.ParquetFile(CACHE / '_cache_train.parquet')
    pair_counts = defaultdict(Counter)
    fr_totals = Counter()
    ar_re = re.compile(r'[ء-يً-ْـ]+')
    fr_re = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
    n_docs = n_lines = 0
    for batch in pf.iter_batches(4096, columns=['Franco', 'Egyptian']):
        d = batch.to_pydict()
        for fr, eg in zip(d['Franco'], d['Egyptian']):
            n_docs += 1
            if n_docs > max_docs:
                break
            fls = fr.split('\n')
            els = eg.split('\n')
            if len(fls) != len(els):
                continue
            for fl, el in zip(fls, els):
                fw = fr_re.findall(fl.lower())
                aw = ar_re.findall(el)
                if not fw or not aw:
                    continue
                # Fast exact-length or near-exact-length alignment (handles >60% of lines cleanly at C speed!)
                if len(fw) == len(aw):
                    n_lines += 1
                    for f, a in zip(fw, aw):
                        if len(f) >= 2 and len(a) >= 2:
                            pair_counts[f][a] += 1
                            fr_totals[f] += 1
                elif abs(len(fw) - len(aw)) <= 2 and len(fw) >= 4:
                    # Merge common 'el '/'w ' prefixes in Franco to match Arabic 'ال'/'و'
                    merged_f = []
                    k = 0
                    while k < len(fw):
                        if fw[k] in ('el', 'al', 'w', 'we', 'fe', 'be', 'le', 'ya') and k + 1 < len(fw):
                            merged_f.append(fw[k] + '_' + fw[k + 1])
                            k += 2
                        else:
                            merged_f.append(fw[k])
                            k += 1
                    if len(merged_f) == len(aw):
                        n_lines += 1
                        for f, a in zip(merged_f, aw):
                            if len(a) >= 2:
                                pair_counts[f][a] += 1
                                fr_totals[f] += 1
        if n_docs >= max_docs:
            break
    # Prune rare noisy entries (keep fr keys with total >= 3, top-8 Arabic spellings per fr)
    compact = {}
    for f, tot in fr_totals.items():
        if tot >= 3:
            compact[f] = (tot, dict(pair_counts[f].most_common(8)))
    print(f"Built training-only Franco->Arabic lexicon: {len(compact):,} Franco keys from {n_docs:,} docs / {n_lines:,} aligned lines in {time.time()-t0:.1f}s", flush=True)
    with LEX_PATH.open('wb') as fh:
        pickle.dump(compact, fh, protocol=5)
    return compact

def lex_logprob(lex, fr_str, ar_str):
    """Smoothed log P_train(ar | fr) using both exact token and prefix-joined key."""
    key1 = fr_str.lower().strip().replace(' ', '_')
    key2 = fr_str.lower().strip().split()[-1] if fr_str.strip() else ''
    ar_c = ar_str.strip()
    for k in (key1, key2):
        entry = lex.get(k)
        if entry:
            tot, cmap = entry
            cnt = cmap.get(ar_c, 0)
            return math.log((cnt + 0.15) / (tot + 1.5)), math.log1p(cnt), math.log1p(tot)
    return -5.0, 0.0, 0.0

if __name__ == '__main__':
    lex = build_lexicon(460000)
    # Quick sanity check on real examples!
    for fr, a, b in [('sa7bt', 'صاحبة', 'سحبت'), ('el felfel', 'الفلافل', 'الفلفل'), ('3shan', 'عشان', 'لأن'), ('3am', 'عم', 'ابني')]:
        print(f"{fr:10s} | {a}: phon={phon_sim(fr,a):.3f} clue={arabizi_clue_score(fr,a):+.2f} lex={lex_logprob(lex,fr,a)[0]:+.2f} | {b}: phon={phon_sim(fr,b):.3f} clue={arabizi_clue_score(fr,b):+.2f} lex={lex_logprob(lex,fr,b)[0]:+.2f}")
