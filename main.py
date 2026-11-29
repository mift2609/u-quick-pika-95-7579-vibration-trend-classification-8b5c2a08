# SPDX-License-Identifier: MIT
"""Vibration trend classification and onset estimation.

Reads each .in file in MAKEFUN_INPUT_DIR (a JSON object with "timestamps" and
"values": an irregularly sampled vibration series) and writes the matching
.out file in MAKEFUN_OUTPUT_DIR: {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Standard library only; deterministic.
"""

import json
import math
import os
import sys
from bisect import bisect_left

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


# ---------------------------------------------------------------- utilities

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs, center=None):
    """Robust standard-deviation estimate from the median absolute deviation."""
    if len(xs) < 2:
        return 0.0
    c = median(xs) if center is None else center
    return 1.4826 * median([abs(x - c) for x in xs])


# ------------------------------------------------------- floor / active split

def split_floor(y):
    """Return the set of indices judged to be low inactive (floor) readings.

    Floor readings form a low cluster far below the active level.  We
    repeatedly peel off the lowest cluster of the sorted log-values whose
    separating gap is at least ~1.45x and whose median sits far below the
    median of what remains (0.35x for the first peel, 0.22x afterwards, so a
    genuine lower operating regime is not eaten layer by layer).  Without
    such a split every reading is active.
    """
    n = len(y)
    floor = set()
    rest = list(range(n))
    ratio = 0.35
    while len(rest) >= 4:
        order = sorted(rest, key=lambda i: y[i])
        sy = [y[i] for i in order]
        m = len(order)
        # among qualifying splits take the one with the LARGEST separating
        # gap, so a split inside the floor cluster itself (values spread by
        # a uniform multiplier can show 1.45x micro-gaps) does not win over
        # the true floor/active boundary
        found = None
        best_gap = None
        for k in range(2, m - 1):
            if k > 0.8 * m:
                break
            gap = sy[k] - sy[k - 1]
            if gap < math.log(1.45):
                continue
            low_med = median(sy[:k])
            high_med = median(sy[k:])
            if low_med <= high_med + math.log(ratio):
                if best_gap is None or gap > best_gap:
                    best_gap = gap
                    found = order[:k]
        if found is None:
            break
        floor.update(found)
        rest = [i for i in rest if i not in floor]
        ratio = 0.22
    return floor


# ------------------------------------------------------------ glitch removal

def mark_glitches(t, y):
    """Indices of isolated glitch readings within the active series.

    A glitch deviates strongly from a short rolling median while its
    neighbours sit at a consistent level; runs of at most two are glitches,
    longer runs are treated as genuine signal (steps, spikes, transients).
    """
    n = len(y)
    if n < 5:
        return set()
    resid = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        neigh = [y[j] for j in range(lo, hi) if j != i]
        resid.append(y[i] - median(neigh))
    sig = mad_sigma(resid)
    thresh = max(math.log(2.0), 5.0 * sig)
    bad = [abs(r) > thresh for r in resid]
    out = set()
    i = 0
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        if j - i <= 2:
            out.update(range(i, j))
        i = j
    return out


# ------------------------------------------------------------------- blocks

def make_blocks(t, y, target=160):
    """Aggregate consecutive readings into blocks; return (bt, by, counts)."""
    n = len(t)
    if n == 0:
        return [], [], []
    size = max(1, math.ceil(n / target))
    bt, by, cnt = [], [], []
    for s in range(0, n, size):
        e = min(n, s + size)
        bt.append(median(t[s:e]))
        by.append(median(y[s:e]))
        cnt.append(e - s)
    return bt, by, cnt


def smooth3(xs):
    n = len(xs)
    if n < 3:
        return list(xs)
    out = [xs[0]]
    for i in range(1, n - 1):
        out.append(median([xs[i - 1], xs[i], xs[i + 1]]))
    out.append(xs[-1])
    return out


# ------------------------------------------------------------- segment scans

def best_two_mean_split(by):
    """Split index minimising the two-constant-segment squared error."""
    nb = len(by)
    if nb < 4:
        return None, 0.0
    pre = [0.0] * (nb + 1)
    pre2 = [0.0] * (nb + 1)
    for i, v in enumerate(by):
        pre[i + 1] = pre[i] + v
        pre2[i + 1] = pre2[i] + v * v

    def sse(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = pre[b] - pre[a]
        return (pre2[b] - pre2[a]) - s * s / m

    best_s, best_cost = None, None
    for s in range(2, nb - 1):
        c = sse(0, s) + sse(s, nb)
        if best_cost is None or c < best_cost:
            best_s, best_cost = s, c
    if best_s is None:
        return None, 0.0
    dl = median(by[:best_s])
    dr = median(by[best_s:])
    return best_s, dr - dl


def lin_fit(ts, ys):
    """Least-squares slope/intercept; returns (slope, intercept)."""
    n = len(ts)
    if n < 2:
        return 0.0, ys[0] if ys else 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    num = sum((a - mt) * (b - my) for a, b in zip(ts, ys))
    den = sum((a - mt) ** 2 for a in ts)
    if den <= 0:
        return 0.0, my
    slope = num / den
    return slope, my - slope * mt


def _seg_sums(ts, ys):
    """Prefix sums enabling O(1) segment SSE for const and linear models."""
    n = len(ts)
    st = [0.0] * (n + 1)
    sy_ = [0.0] * (n + 1)
    stt = [0.0] * (n + 1)
    sty = [0.0] * (n + 1)
    syy = [0.0] * (n + 1)
    for i in range(n):
        a, b = ts[i], ys[i]
        st[i + 1] = st[i] + a
        sy_[i + 1] = sy_[i] + b
        stt[i + 1] = stt[i] + a * a
        sty[i + 1] = sty[i] + a * b
        syy[i + 1] = syy[i] + b * b
    return st, sy_, stt, sty, syy


def _sse_const(S, a, b):
    _st, sy_, _stt, _sty, syy = S
    m = b - a
    if m <= 0:
        return 0.0
    s = sy_[b] - sy_[a]
    return (syy[b] - syy[a]) - s * s / m


def _sse_lin(S, a, b):
    st, sy_, stt, sty, syy = S
    m = b - a
    if m < 3:
        return _sse_const(S, a, b)
    sx = st[b] - st[a]
    sxy = sty[b] - sty[a]
    sxx = stt[b] - stt[a]
    sy_sum = sy_[b] - sy_[a]
    den = m * sxx - sx * sx
    if den <= 0:
        return _sse_const(S, a, b)
    slope = (m * sxy - sx * sy_sum) / den
    ic = (sy_sum - slope * sx) / m
    sse = (syy[b] - syy[a]) - 2 * slope * sxy - 2 * ic * sy_sum \
        + slope * slope * sxx + 2 * slope * ic * sx + m * ic * ic
    return max(0.0, sse)


def best_const_lin_split(ts, ys, lo=0, hi=None):
    """Split j in (lo, hi) minimising SSE(const on [lo,j)) + SSE(lin on [j,hi)).

    Returns the split index (first element of the right segment) or None.
    """
    if hi is None:
        hi = len(ts)
    if hi - lo < 5:
        return None
    S = _seg_sums(ts, ys)
    best_j, best_c = None, None
    for j in range(lo + 2, hi - 1):
        c = _sse_const(S, lo, j) + _sse_lin(S, j, hi)
        if best_c is None or c < best_c:
            best_j, best_c = j, c
    return best_j


def best_two_mean_split_raw(ts, ys, lo=0, hi=None):
    """Split j in (lo, hi) minimising the two-constant-segment SSE."""
    if hi is None:
        hi = len(ts)
    if hi - lo < 4:
        return None
    S = _seg_sums(ts, ys)
    best_j, best_c = None, None
    for j in range(lo + 2, hi - 1):
        c = _sse_const(S, lo, j) + _sse_const(S, j, hi)
        if best_c is None or c < best_c:
            best_j, best_c = j, c
    return best_j


# -------------------------------------------------------------- onset helpers

def walk_back_onset(t, y, idx_from, level):
    """Walk back from idx_from over consecutive readings above `level`.

    Returns the midpoint between the last at-or-below-level reading and the
    next one; if the walk reaches the start, returns t[0].
    """
    i = idx_from
    while i > 0 and y[i] > level:
        i -= 1
    if y[i] > level:
        return t[0]
    if i + 1 < len(t):
        return 0.5 * (t[i] + t[i + 1])
    return t[i]


def median_crossing_onset(t, y, lo, hi, level):
    """First index j in [lo, hi) that starts the new regime: y[j] itself is
    at/above `level`, at least two thirds of the next few readings are too,
    and the previous few readings sit at/below it.  Onset is the midpoint
    between t[j-1] and t[j].  Returns None when no crossing is found.
    """
    n = len(t)
    for j in range(max(lo, 1), min(hi, n)):
        if y[j] < level:
            continue
        nxt = y[j:min(n, j + 6)]
        need = max(2, int(math.ceil(0.67 * len(nxt)))) if len(nxt) >= 3 else len(nxt)
        if sum(1 for x in nxt if x >= level) < need:
            continue
        prv = y[max(0, j - 5):j]
        if prv and median(prv) <= level:
            return 0.5 * (t[j - 1] + t[j])
    return None


def walk_back_onset_smoothed(t, y, idx_from, level, win=5):
    """Walk back from idx_from over a rolling-median-smoothed series.

    Smoothing keeps a single dipped reading inside a gradual rise from
    stopping the walk far too late.  Returns the midpoint between the last
    at-or-below-level position and the next one.
    """
    half = win // 2
    i = idx_from
    while i > 0:
        seg = y[max(0, i - half):i + half + 1]
        if median(seg) <= level:
            break
        i -= 1
    seg = y[max(0, i - half):i + half + 1]
    if median(seg) > level:
        return t[0]
    if i + 1 < len(t):
        return 0.5 * (t[i] + t[i + 1])
    return t[i]


# ------------------------------------------------------------- classification

def classify(t, v):
    n = len(t)
    y = [math.log(x) for x in v]

    floor = split_floor(y)
    if floor:
        rest = [i for i in range(n) if i not in floor]
        # Guard: a pure time-prefix "floor" cluster that is itself a long,
        # well-sampled regime, followed by a long active group whose values
        # range widely, is a genuine baseline regime (e.g. the flat part
        # before a steep rise), not inactivity.
        if (len(floor) >= 15 and len(rest) >= 15
                and max(t[i] for i in floor) < min(t[i] for i in rest)
                and max(t[i] for i in floor) - min(t[i] for i in floor) >= 14.0
                and t[rest[-1]] - t[rest[0]] >= 14.0):
            rv = [v[i] for i in rest]
            if max(rv) / min(rv) > 1.6:
                floor = set()
    act = [(t[i], y[i]) for i in range(n) if i not in floor]
    if len(act) < 15:
        return "insufficient_data", None
    at = [a for a, _ in act]
    ay = [b for _, b in act]
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    gl = mark_glitches(at, ay)
    clean = [(at[i], ay[i]) for i in range(len(act)) if i not in gl]
    if len(clean) < 12:
        clean = act
    ct = [a for a, _ in clean]
    cy = [b for _, b in clean]

    # noise scale of the cleaned series (first differences kill slow trends)
    diffs = [cy[i + 1] - cy[i] for i in range(len(cy) - 1)]
    sig = mad_sigma(diffs) / math.sqrt(2.0) if diffs else 0.1
    if sig <= 0:
        sig = 0.05

    bt, by, bcnt = make_blocks(ct, cy)
    nb = len(by)
    sy = smooth3(by)
    bsize = len(cy) / max(1, nb)
    sig_blk = max(0.02, 1.1 * sig / math.sqrt(bsize))
    head = max(2, nb // 4)
    l_start = median(sy[:head])
    l_end = median(sy[nb - head:])

    # ---------------------------------------------------------- spike scan
    spike = None  # (onset, peak_log_ratio)
    peak_i = max(range(nb), key=lambda i: sy[i])
    l_peak = sy[peak_i]
    if l_peak - l_start >= max(0.30, 4.0 * sig_blk):
        half = l_start + 0.5 * (l_peak - l_start)
        a = peak_i
        while a > 0 and sy[a - 1] > half:
            a -= 1
        b = peak_i
        while b < nb - 1 and sy[b + 1] > half:
            b += 1
        # elevated raw readings inside the region
        reg_t0, reg_t1 = bt[a], bt[b]
        elev = [(ct[i], cy[i]) for i in range(len(ct)) if reg_t0 <= ct[i] <= reg_t1]
        elev_hi = [e for e in elev if e[1] > half]
        post_blocks = sy[b + 1:]
        if len(post_blocks) >= 2 and len(elev_hi) >= 3:
            l_post = median(post_blocks)
            rec = (l_peak - l_post) / (l_peak - l_start) if l_peak > l_start else 0.0
            span_elev = elev_hi[-1][0] - elev_hi[0][0] if len(elev_hi) >= 2 else 0.0
            # restart transient: peak at the very start of the run, then decay
            run_vals = [e[1] for e in elev_hi]
            transient = False
            if len(run_vals) >= 3:
                mx = max(run_vals)
                if run_vals.index(mx) <= max(0, len(run_vals) // 4):
                    slope, _ = lin_fit([e[0] for e in elev_hi], run_vals)
                    if slope < 0 and run_vals[-1] < l_start + 0.45 * (l_peak - l_start):
                        transient = True
            if rec >= 0.5 and span_elev >= 1.5 and not transient:
                cross = l_start + 0.35 * (l_peak - l_start)
                onset = None
                for i in range(len(ct)):
                    if ct[i] >= reg_t0 and cy[i] > cross:
                        onset = walk_back_onset(ct, cy, i, cross)
                        break
                if onset is not None:
                    spike = (onset, l_peak - l_start)

    # ------------------------------------------------------ step / rise scan
    step = None  # (label, onset, delta)
    s, _delta_mean = best_two_mean_split(by)
    if s is not None:
        dl = median(by[:s])
        dr = median(by[s:])
        delta = dr - dl
        n_left = max(1, sum(bcnt[:s]))
        n_right = max(1, sum(bcnt[s:]))
        # significance of a median difference given the segment sizes
        d_thresh = max(0.15, 6.25 * sig * math.sqrt(1.0 / n_left + 1.0 / n_right))
        if delta >= d_thresh:
            post_t, post_y = bt[s:], by[s:]
            slope, _ic = lin_fit(post_t, post_y)
            rise_span = slope * (post_t[-1] - post_t[0]) if len(post_t) >= 2 else 0.0
            third = max(1, len(post_y) // 3)
            late_gain = median(post_y[len(post_y) - third:]) - median(post_y[:third])
            # raw index where the right segment begins
            raw0 = bisect_left(ct, bt[s])
            if raw0 >= len(ct):
                raw0 = len(ct) - 1
            braw = max(1, int(round(bsize)))
            if rise_span >= 0.30 and late_gain >= 0.22:
                # Primary onset: walk back over a smoothed series to just
                # above the pre-change level (robust when the baseline has
                # structure such as two operating regimes).
                level = dl + max(0.10, 0.8 * sig)
                onset = walk_back_onset_smoothed(ct, cy, raw0, level)
                # Second estimate: the kink of a const-then-linear fit.
                # The walk-back is biased late (it waits for a level
                # crossing) and the kink is biased early (it absorbs noise),
                # so when the baseline is homogeneous and the two estimates
                # disagree moderately, average them.  When they disagree
                # strongly the rise is very shallow and the kink wins.
                # A structured baseline (two operating regimes) makes the
                # kink fire spuriously early, so it is not trusted there.
                jb = best_const_lin_split(bt, by)
                if jb is not None and jb >= 4:
                    seg = by[:jb]
                    _s2, seg_delta = best_two_mean_split(seg)
                    if seg_delta < 0.15:
                        rc = bisect_left(ct, bt[jb])
                        hw = max(2 * braw + 4, 12)
                        j = best_const_lin_split(ct, cy, max(0, rc - hw),
                                                 min(len(ct), rc + hw))
                        tk = None
                        if j is not None and 0 < j < len(ct):
                            tk = 0.5 * (ct[j - 1] + ct[j])
                        if tk is not None:
                            if onset - tk > 12.0:
                                onset = tk
                            elif 3.0 <= onset - tk <= 12.0:
                                onset = 0.5 * (onset + tk)
                step = ("sustained_rise", onset, delta)
            else:
                hw = max(3 * braw, 10)
                w_lo, w_hi = max(0, raw0 - hw), min(len(ct), raw0 + hw)
                onset = median_crossing_onset(ct, cy, w_lo, w_hi, dl + 0.5 * delta)
                if onset is None:
                    j = best_two_mean_split_raw(ct, cy, w_lo, w_hi)
                    if j is not None and 0 < j < len(ct):
                        onset = 0.5 * (ct[j - 1] + ct[j])
                if onset is None:
                    onset = walk_back_onset(ct, cy, raw0, dl + 0.18 * delta)
                step = ("step_stable", onset, delta)

    # ------------------------------------------------------- confirmation
    def confirmed(onset, is_spike):
        pre = [a for a in at if a < onset]
        post = [a for a in at if a >= onset]
        if len(pre) < 6 or (pre and pre[-1] - pre[0] < 10.0):
            return False
        if len(post) < 7 or (post and post[-1] - post[0] < 14.0):
            return False
        return True

    spike_ok = spike is not None and confirmed(spike[0], True)
    step_ok = step is not None and confirmed(step[1], False)

    if spike_ok and step_ok:
        # both shapes present: prefer the persistent change unless the spike
        # is far stronger and the step marginal
        if spike[1] > 1.6 * step[2]:
            return "spike_recovery", spike[0]
        return step[0], step[1]
    if spike_ok:
        return "spike_recovery", spike[0]
    if step_ok:
        return step[0], step[1]

    # ---------------------------------------------------------- rule C
    # a clear upward departure confined to the very end
    base_n = max(6, int(0.6 * len(cy)))
    l_base = median(cy[:base_n])
    thresh = l_base + max(math.log(1.3), 3.0 * sig)
    k = 0
    while k < len(cy) and cy[len(cy) - 1 - k] > thresh:
        k += 1
    if 2 <= k <= 5:
        first_elev_i = len(cy) - k
        # decaying back toward baseline => restart transient, not rule C
        tail = cy[first_elev_i:]
        if not (len(tail) >= 3 and tail[-1] < tail[0] - 0.3 * (max(tail) - l_base)):
            # return to an earlier high regime? compare with the top decile
            # of the pre-tail series
            pre_sorted = sorted(cy[:first_elev_i])
            top = pre_sorted[int(0.9 * len(pre_sorted))] if pre_sorted else l_base
            tail_med = median(tail)
            if tail_med > top + max(math.log(1.15), 2.0 * sig):
                # time condition on full active timestamps (glitches kept)
                ft = ct[first_elev_i]
                ai = bisect_left(at, ft)
                pre_t = at[ai - 1] if ai > 0 else at[0]
                mid = 0.5 * (pre_t + ft)
                if at[-1] - mid < 7.0:
                    return "insufficient_data", None
    return "no_change", None


# ---------------------------------------------------------------------- main

def solve_file(path, out_path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.read())
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if label in CHANGE_LABELS:
        onset = round(float(onset), 4)
        onset = min(max(onset, t[0]), t[-1])
    else:
        onset = None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        solve_file(os.path.join(in_dir, fn), os.path.join(out_dir, fn[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
