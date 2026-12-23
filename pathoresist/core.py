"""Exact rational model of accuracy vs visual/textual resistance.

Self-defined lab model (not the paper's benchmark): an item population
with difficulties d in {0, 1/2, ..., 4}; a model has visual evidence v,
text/prior evidence p and text susceptibility alpha.  It answers
correctly iff the evidence for the correct option beats difficulty:

  original        v + p > d
  no image        p > d
  conflicting     v + p > d + alpha * t     (t = conflict strength)

Visual resistance (conditional) = share of originally-correct items
that stop being correct without the image.  Textual resistance
(conditional) = share of originally-correct items still correct under
conflicting text.  All arithmetic is Fraction-exact.
"""

from fractions import Fraction as F
from itertools import product
from math import comb

DIFFICULTIES = [F(i, 2) for i in range(9)]  # 0 .. 4 step 1/2


def metrics(v, p, alpha=F(1), t=F(2), difficulties=DIFFICULTIES):
    """Return dict of exact metrics for one model on the population."""
    n = len(difficulties)
    correct = [d for d in difficulties if v + p > d]
    acc = F(len(correct), n)
    no_image = F(sum(1 for d in difficulties if p > d), n)
    conflict = F(sum(1 for d in difficulties if v + p > d + alpha * t), n)
    if correct:
        vr_cond = F(sum(1 for d in correct if not p > d), len(correct))
        tr_cond = F(
            sum(1 for d in correct if v + p > d + alpha * t), len(correct)
        )
    else:
        vr_cond = tr_cond = None
    vr_uncond = F(sum(1 for d in difficulties if not p > d), n)
    return {
        "acc": acc,
        "no_image_acc": no_image,
        "conflict_acc": conflict,
        "vr_cond": vr_cond,
        "tr_cond": tr_cond,
        "vr_uncond": vr_uncond,
    }


def model_grid():
    """Census grid: v, p in halves, alpha in {0,1/2,1,3/2,2}."""
    out = []
    for v in [F(i, 2) for i in range(9)]:
        for p in [F(i, 2) for i in range(7)]:
            if v + p == 0:
                continue
            for alpha in [F(0), F(1, 2), F(1), F(3, 2), F(2)]:
                m = metrics(v, p, alpha)
                out.append((v, p, alpha, m))
    return out


# --- outcome-pattern census -------------------------------------------
# A pattern is (original, no_image, conflict, abstains_without_correct)
# each 0/1.  A "model" in the census is a distribution over the 16
# patterns with denominator m (counts summing to m).

PATTERNS = list(product([0, 1], repeat=4))


def compositions(m, k):
    if k == 1:
        yield (m,)
        return
    for i in range(m + 1):
        for rest in compositions(m - i, k - 1):
            yield (i,) + rest


def pattern_metrics(counts):
    """Metrics of a pattern-count distribution (denominator = sum)."""
    m = sum(counts)
    a = sum(c for c, pat in zip(counts, PATTERNS) if pat[0])
    if a == 0:
        return None
    vr_cond = F(
        sum(c for c, pat in zip(counts, PATTERNS) if pat[0] and not pat[1]), a
    )
    tr_cond = F(
        sum(c for c, pat in zip(counts, PATTERNS) if pat[0] and pat[2]), a
    )
    vr_uncond = F(
        sum(c for c, pat in zip(counts, PATTERNS) if not pat[1]), m
    )
    return {"acc": F(a, m), "vr_cond": vr_cond, "tr_cond": tr_cond,
            "vr_uncond": vr_uncond}


def resistance_range_by_accuracy(m):
    """For each accuracy level, min/max conditional resistances over
    every pattern distribution with denominator m."""
    rng = {}
    for counts in compositions(m, 16):
        pm = pattern_metrics(counts)
        if pm is None:
            continue
        r = rng.setdefault(pm["acc"], [F(1), F(0), F(1), F(0)])
        r[0] = min(r[0], pm["vr_cond"])
        r[1] = max(r[1], pm["vr_cond"])
        r[2] = min(r[2], pm["tr_cond"])
        r[3] = max(r[3], pm["tr_cond"])
    return rng


def definition_reversals(m):
    """Pairs of pattern-distributions (denominator m) whose visual
    resistance ranking flips between conditional and unconditional
    definitions."""
    models = []
    for counts in compositions(m, 16):
        pm = pattern_metrics(counts)
        if pm is not None:
            models.append((pm["vr_cond"], pm["vr_uncond"]))
    rev = tie_c = tie_u = total = 0
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            dc = models[i][0] - models[j][0]
            du = models[i][1] - models[j][1]
            total += 1
            if dc * du < 0:
                rev += 1
            elif dc == 0 and du != 0:
                tie_c += 1
            elif du == 0 and dc != 0:
                tie_u += 1
    return {"models": len(models), "pairs": total, "reversals": rev,
            "tie_cond_only": tie_c, "tie_uncond_only": tie_u}


# --- chance baseline / sample size ------------------------------------

def binom_tail(n, k, p):
    """P(X >= k) for X ~ Binomial(n, p), exact."""
    return sum(F(comb(n, i)) * p ** i * (1 - p) ** (n - i)
               for i in range(k, n + 1))


def leak_corrected(no_image_acc, options=4):
    """Chance-corrected prior leakage: (obs - 1/K) / (1 - 1/K)."""
    chance = F(1, options)
    return (no_image_acc - chance) / (1 - chance)


def conditional_variance_inflation(acc):
    """Variance of a conditional-on-correct estimate vs the same n
    unconditional: effective sample is acc*n, inflation 1/acc."""
    return 1 / acc


# --- aggregation -------------------------------------------------------

def weighted_mean(values, weights):
    return sum(v * w for v, w in zip(values, weights)) / sum(weights)


def prompt_sign_census(weights, magnitudes):
    """All 2^6 sign patterns of per-task prompt gains: how often the
    weighted aggregate disagrees with the majority of tasks."""
    agg_pos_majority_neg = agg_neg_majority_pos = agg_pos = 0
    total = 0
    for signs in product([1, -1], repeat=len(weights)):
        total += 1
        agg = sum(w * s * g for w, s, g in zip(weights, signs, magnitudes))
        n_pos = sum(1 for s in signs if s > 0)
        if agg > 0:
            agg_pos += 1
            if n_pos * 2 < len(weights):
                agg_pos_majority_neg += 1
        elif agg < 0 and n_pos * 2 > len(weights):
            agg_neg_majority_pos += 1
    return {"total": total, "agg_pos": agg_pos,
            "agg_pos_majority_neg": agg_pos_majority_neg,
            "agg_neg_majority_pos": agg_neg_majority_pos}


def composite_flip_threshold(acc1, res1, acc2, res2):
    """lambda where acc + lambda*resistance ranking flips, or None if
    one model dominates / they tie on both."""
    da = acc1 - acc2
    dr = res1 - res2
    if da == 0 or dr == 0 or (da > 0) == (dr > 0):
        return None
    return abs(da) / abs(dr)


def tradeoff_census(step=20):
    """Pairs on an acc x resistance grid (twentieths) with a genuine
    trade-off: distribution of flip thresholds lambda."""
    vals = [F(i, step) for i in range(step + 1)]
    thresholds = []
    for a1, r1, a2, r2 in product(vals, repeat=4):
        lam = composite_flip_threshold(a1, r1, a2, r2)
        if lam is not None:
            thresholds.append(lam)
    thresholds.sort()
    return thresholds


def absent_option_score(abstain_rate, partial_credit=F(0)):
    """Score when the correct option is absent: abstaining earns 1,
    picking a distractor earns partial_credit (0 = strict)."""
    return abstain_rate + (1 - abstain_rate) * partial_credit
