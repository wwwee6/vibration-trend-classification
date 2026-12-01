"""Vibration Trend Classification and Onset Estimation.

Reads a JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
as a JSON line to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change, insufficient_data.
Pure Python standard library.
"""

import json
import math
import os
import sys


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def rolling_median(vals, half=2):
    out = []
    n = len(vals)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def split_floor(times, values):
    """Separate low inactive (floor) readings from active readings.

    Floor readings form a tight low cluster separated from the active
    cluster by the largest multiplicative gap in the sorted values.
    Returns (active_times, active_values) with glitches kept.
    """
    n = len(values)
    if n < 8:
        return list(times), list(values)
    sv = sorted(values)
    best_ratio = 1.0
    best_j = -1
    for j in range(n - 1):
        a, b = sv[j], sv[j + 1]
        if a > 0 and b / a > best_ratio:
            best_ratio = b / a
            best_j = j
    if best_j < 0 or best_ratio < 1.45:
        return list(times), list(values)
    low = sv[: best_j + 1]
    high = sv[best_j + 1 :]
    # Low group must be a minority and sit well below the active level.
    if len(low) > 0.55 * n or len(low) < 3:
        return list(times), list(values)
    if high[0] < 1.8 * median(low):
        return list(times), list(values)
    thr = math.sqrt(low[-1] * high[0])
    # Floor readings are interleaved with active readings in time: some
    # floor reading comes after the first active one. A genuine first
    # stage of a rise is contiguous at the start, so it fails this test
    # and is kept as data.
    first_active_t = min(t for t, v in zip(times, values) if v > thr)
    interleaved = any(
        t > first_active_t for t, v in zip(times, values) if v <= thr
    )
    if not interleaved and high[0] < 6.0 * median(low):
        return list(times), list(values)
    at = [t for t, v in zip(times, values) if v > thr]
    av = [v for v in values if v > thr]
    if len(at) < 4:
        return list(times), list(values)
    return at, av


def remove_glitches(times, values):
    """Drop isolated single readings that jump away from and back to the
    local level shared by their neighbours. Returns filtered (times, values)
    plus the set of kept indices into the input arrays."""
    n = len(values)
    if n < 5:
        return list(times), list(values), list(range(n))
    keep = []
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        neigh = [values[j] for j in range(lo, hi) if j != i]
        loc = median(neigh)
        v = values[i]
        if loc > 0 and (v > 2.3 * loc or v < 0.42 * loc):
            prev_ok = i > 0 and 0.6 * loc <= values[i - 1] <= 1.6 * loc
            next_ok = i < n - 1 and 0.6 * loc <= values[i + 1] <= 1.6 * loc
            if prev_ok and next_ok:
                continue  # isolated glitch
        keep.append(i)
    return [times[i] for i in keep], [values[i] for i in keep], keep


def classify(times, values):
    """Return (label, onset_time_or_None). times/values are the raw series."""
    at, av = split_floor(times, values)
    # Rules A and B: judged on active readings, glitches included.
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    gt, gv, _ = remove_glitches(at, av)
    if len(gt) < 8:
        return "no_change", None
    # Very dense series are binned down so the scan stays well inside the
    # per-case time cap; counts and spans above already used the full
    # active series, and dense bins are narrow in time.
    if len(gt) > 1500:
        bins = (len(gt) + 1499) // 1500
        bt, bv = [], []
        for i in range(0, len(gt), bins):
            bt.append(median(gt[i : i + bins]))
            bv.append(median(gv[i : i + bins]))
        gt, gv = bt, bv
    sm = rolling_median(gv, half=2)
    n = len(gt)

    def pre_level(k):
        # Robust level of the flat baseline before index k. A long window
        # is used because the noise is correlated: a short window can sit
        # inside one low or high patch and misread the level.
        return median(sm[max(0, k - 40) : k]) if k > 0 else sm[0]

    def find_return(k, base):
        """First index after k where the smoothed series is back near base
        for at least 3 consecutive readings, or None."""
        run = 0
        for i in range(k, n):
            if sm[i] < base * 1.08:
                run += 1
                if run >= 3:
                    return i - 2
            else:
                run = 0
        return None

    def excursions(base, start):
        """Count distinct elevated excursions (smoothed > 1.3x base) at or
        after index start."""
        count = 0
        inside = False
        for i in range(start, n):
            if sm[i] > base * 1.3:
                if not inside:
                    count += 1
                    inside = True
            elif sm[i] < base * 1.15:
                inside = False
        return count

    def confirmed(onset, base, end_med, label):
        pre_t = [t for t in at if t < onset]
        post_at = [t for t in at if t >= onset]
        ok_pre = len(pre_t) >= 6 and (
            pre_t[-1] - pre_t[0] >= 10.0 if pre_t else False
        )
        ok_post = len(post_at) >= 7 and (
            post_at[-1] - post_at[0] >= 14.0 if post_at else False
        )
        if label == "spike_recovery":
            ok_post = ok_post and end_med < base * 1.45
        return ok_pre and ok_post

    # Dedicated spike pass: a brief tall spike can be diluted out of the
    # median windows the main scan uses, so look for a run of smoothed
    # values far above the series-wide level first. Only a clear spike
    # shape returns from here; anything else falls through to the scan.
    gbase = median(sm)
    if gbase > 0:
        j = 1
        while j < n - 2:
            if (
                sm[j] > gbase * 1.5
                and sm[j + 1] > gbase * 1.5
                and sm[j + 2] > gbase * 1.5
                and gt[j - 1] - gt[0] >= 10.0
            ):
                base = pre_level(j)
                post_v = sm[j:]
                end_med = median(post_v[-max(5, len(post_v) // 4) :])
                peak_med = 0.0
                peak_pos = 0
                for i in range(len(post_v)):
                    w = median(post_v[i : i + 5])
                    if w > peak_med:
                        peak_med = w
                        peak_pos = i
                dip_med = min(
                    (median(post_v[i : i + 5]) for i in range(peak_pos, len(post_v))),
                    default=end_med,
                )
                elevated = sum(1 for x in post_v if x > base * 1.3)
                if (
                    peak_med > base * 1.5
                    and peak_med > end_med * 1.28
                    and dip_med < peak_med * 0.72
                    and elevated >= 3
                ):
                    onset = 0.5 * (gt[j - 1] + gt[j])
                    if confirmed(onset, base, end_med, "spike_recovery"):
                        return "spike_recovery", onset
                break
            j += 1

    k = 6  # need at least 6 pre readings spanning at least 10 days
    while k < n - 1:
        if gt[k - 1] - gt[0] < 10.0:
            k += 1
            continue
        base = pre_level(k)
        if base <= 0:
            k += 1
            continue
        nxt = sm[k : k + 14]
        med_next = median(nxt)
        persist = sum(1 for x in nxt if x > base * 1.10)
        immediate = median(sm[k : k + 4])
        if not (
            med_next > base * 1.15
            and immediate > base * 1.12
            and persist >= max(3, int(0.6 * len(nxt)))
        ):
            k += 1
            continue

        # Departure candidate at index k. Onset estimate: midpoint between
        # the last pre and first post active readings.
        onset = 0.5 * (gt[k - 1] + gt[k])
        post_t = gt[k:]
        post_v = sm[k:]

        end_med = median(post_v[-max(5, len(post_v) // 4) :])
        # Peak of the smoothed post segment over short windows.
        peak_med = 0.0
        for i in range(len(post_v)):
            peak_med = max(peak_med, median(post_v[i : i + 5]))

        # Restart transient: elevation starts right after a long silent gap
        # and decays straight back within a few days.
        gap_before = gt[k] - gt[k - 1] if k > 0 else 0.0
        ret = find_return(k, base)
        if (
            gap_before > 7.0
            and ret is not None
            and gt[ret] - gt[k] < 5.0
            and post_v[0] >= 0.9 * peak_med
        ):
            k = ret + 1
            continue

        # A modest excursion that returns to baseline quickly is a
        # temporary effect (noise, a cycle crest), not a departure:
        # skip past it and keep scanning.
        if ret is not None and gt[ret] - gt[k] < 21.0:
            excursion_peak = max(sm[k : ret + 1]) if ret >= k else 0.0
            if excursion_peak < base * 1.5:
                k = ret + 1
                continue

        # A spike peaks and then dips back close to the baseline, even if
        # the final level sits slightly above the old one. A step never
        # dips back after its transition.
        peak_pos = 0
        run_best = 0.0
        for i in range(len(post_v)):
            w = median(post_v[i : i + 5])
            if w > run_best:
                run_best = w
                peak_pos = i
        dip_med = min(
            (median(post_v[i : i + 5]) for i in range(peak_pos, len(post_v))),
            default=end_med,
        )
        elevated = sum(1 for x in post_v if x > base * 1.3)
        # Shape test: a spike rises well above its own final level and
        # falls substantially from its peak; a step (even with a brief
        # overshoot) ends essentially at its peak, and a rise ends at its
        # peak too. Recovery may land somewhat above the old baseline.
        is_spike = (
            peak_med > base * 1.5
            and peak_med > end_med * 1.28
            and dip_med < peak_med * 0.72
            and elevated >= 3
        )
        if is_spike and excursions(base, 0) >= 3:
            # Many comparable elevations are an operating pattern,
            # not a single genuine spike.
            is_spike = False

        if end_med >= base * 1.18 and not is_spike:
            # Step or sustained rise: does the level keep climbing after
            # the transition settles?
            third = max(3, len(post_v) // 3)
            settled = median(post_v[:third])
            if end_med >= settled * 1.25 and post_t[-1] - post_t[0] >= 14.0:
                label = "sustained_rise"
            else:
                label = "step_stable"
        elif is_spike:
            label = "spike_recovery"
        else:
            # Temporary effect: it departs and comes back without meeting
            # the spike shape. Resume scanning after it ends.
            if ret is None:
                return "insufficient_data", None
            k = ret + 1
            continue

        if label == "sustained_rise":
            # The scan candidate fires where the level first wanders up,
            # which can be well before the rise truly starts. Re-localise:
            # the onset is where the smoothed series crosses 1.35x the
            # pre level and stays above it.
            thr_r = base * 1.35
            j = max(1, k - 20)
            while j < n - 1:
                if sm[j] > thr_r and median(sm[j : j + 6]) > thr_r:
                    onset = 0.5 * (gt[j - 1] + gt[j])
                    break
                j += 1

        # Confirmation requirements for a genuine change.
        pre_t = [t for t in at if t < onset]
        post_at = [t for t in at if t >= onset]
        ok_pre = len(pre_t) >= 6 and (pre_t[-1] - pre_t[0] >= 10.0 if pre_t else False)
        ok_post = len(post_at) >= 7 and (
            post_at[-1] - post_at[0] >= 14.0 if post_at else False
        )
        if label == "spike_recovery":
            ok_post = ok_post and end_med < base * 1.45
        if ok_pre and ok_post:
            return label, onset
        # A departure that cannot be confirmed: if it runs to the very end
        # it is the ambiguous tail zone of rules C/confirmation; if it came
        # back, keep scanning after it.
        if ret is None or end_med >= base * 1.18:
            return "insufficient_data", None
        k = ret + 1

    return "no_change", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.loads(f.readline())
    times = [float(x) for x in data["timestamps"]]
    values = [float(x) for x in data["values"]]
    label, onset = classify(times, values)
    if onset is not None:
        onset = min(max(onset, times[0]), times[-1])
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = []
    if os.path.isdir(in_dir):
        names = [x for x in os.listdir(in_dir) if x.endswith(".in")]
    for name in sorted(names):
        stem = name[:-3]
        process_file(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))
    if not names and len(sys.argv) >= 3:
        process_file(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
