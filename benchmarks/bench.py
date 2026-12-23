"""Benchmark tables for pathoresist-lab.  Run: python3 -m benchmarks.bench"""

from fractions import Fraction as F

from pathoresist.core import (
    absent_option_score,
    binom_tail,
    composite_flip_threshold,
    conditional_variance_inflation,
    definition_reversals,
    leak_corrected,
    metrics,
    model_grid,
    prompt_sign_census,
    resistance_range_by_accuracy,
    tradeoff_census,
    weighted_mean,
)


def pct(x):
    return f"{float(x) * 100:.2f}%"


def table1_archetypes():
    print("== 1. Same accuracy, different grounding (v=visual, p=prior, "
          "alpha=text susceptibility) ==")
    rows = [
        ("grounded      v=3   p=0   a=1", F(3), F(0), F(1)),
        ("balanced      v=3/2 p=3/2 a=1", F(3, 2), F(3, 2), F(1)),
        ("prior-heavy   v=1   p=2   a=1", F(1), F(2), F(1)),
        ("general       v=2   p=1   a=1/2", F(2), F(1), F(1, 2)),
        ("specialist    v=5/2 p=1   a=3/2", F(5, 2), F(1), F(3, 2)),
        ("weak-grounded v=2   p=0   a=1", F(2), F(0), F(1)),
    ]
    for name, v, p, a in rows:
        m = metrics(v, p, a)
        print(f"  {name}: acc {pct(m['acc'])}  no-image {pct(m['no_image_acc'])}"
              f"  VRcond {pct(m['vr_cond'])}  TRcond {pct(m['tr_cond'])}")


def table2_census_same_accuracy():
    print("== 2. Census of (v,p,alpha) grid: pairs with identical accuracy ==")
    mods = model_grid()
    same = [(x, y) for i, x in enumerate(mods) for y in mods[i + 1:]
            if x[3]["acc"] == y[3]["acc"]]
    vr_diff = sum(1 for x, y in same if x[3]["vr_cond"] != y[3]["vr_cond"])
    tr_diff = sum(1 for x, y in same if x[3]["tr_cond"] != y[3]["tr_cond"])
    opposite = sum(1 for x, y in same
                   if (x[3]["vr_cond"] - y[3]["vr_cond"])
                   * (x[3]["tr_cond"] - y[3]["tr_cond"]) < 0)
    print(f"  models {len(mods)}, same-accuracy pairs {len(same)}")
    print(f"  VRcond differs in {vr_diff} ({pct(F(vr_diff, len(same)))}), "
          f"max gap {pct(max(abs(x[3]['vr_cond'] - y[3]['vr_cond']) for x, y in same))}")
    print(f"  TRcond differs in {tr_diff} ({pct(F(tr_diff, len(same)))}), "
          f"max gap {pct(max(abs(x[3]['tr_cond'] - y[3]['tr_cond']) for x, y in same))}")
    print(f"  VR and TR rank the pair oppositely in {opposite} "
          f"({pct(F(opposite, len(same)))})")


def table3_pattern_range():
    print("== 3. Pattern census (denominator 8): resistance range at each "
          "accuracy ==")
    rng = resistance_range_by_accuracy(8)
    for acc in sorted(rng):
        r = rng[acc]
        print(f"  acc {pct(acc)}: VRcond in [{pct(r[0])}, {pct(r[1])}], "
              f"TRcond in [{pct(r[2])}, {pct(r[3])}]")


def table4_definition_reversals():
    print("== 4. Conditional vs unconditional visual resistance "
          "(pattern census, denominator 3) ==")
    r = definition_reversals(3)
    print(f"  models {r['models']}, pairs {r['pairs']}, ranking reversals "
          f"{r['reversals']} ({pct(F(r['reversals'], r['pairs']))})")
    print(f"  tied conditionally but not unconditionally: {r['tie_cond_only']}; "
          f"tied unconditionally but not conditionally: {r['tie_uncond_only']}")


def table5_chance_and_n():
    print("== 5. No-image accuracy vs guessing (K=4 options) ==")
    for obs in [F(1, 4), F(3, 10), F(2, 5), F(1, 2), F(2, 3)]:
        print(f"  observed no-image {pct(obs)}: chance-corrected leakage "
              f"{pct(leak_corrected(obs))}")
    for n in (50, 100, 200, 400, 800, 1600):
        k = int(n * F(35, 100))
        print(f"  n={n}: P(no-image acc >= 35% | pure guessing) = "
              f"{float(binom_tail(n, k, F(1, 4))):.3g}")
    for acc in (F(9, 10), F(3, 4), F(1, 2), F(3, 10)):
        print(f"  acc {pct(acc)}: conditional-estimate variance inflation "
              f"x{float(conditional_variance_inflation(acc)):.2f}, "
              f"effective n of 1600 = {1600 * acc}")


def table6_simpson():
    print("== 6. Aggregation: better on every task, worse in aggregate ==")
    base = [F(9, 10), F(17, 20), F(4, 5), F(3, 5), F(1, 2), F(2, 5)]
    spec = [b + F(1, 20) for b in base]
    wg = [F(3, 10), F(3, 10), F(1, 5), F(1, 10), F(1, 20), F(1, 20)]
    ws = list(reversed(wg))
    print(f"  accuracy: general {pct(weighted_mean(base, wg))} vs "
          f"specialist(+5pt/task) {pct(weighted_mean(spec, ws))}")
    vr_g = [F(9, 10), F(4, 5), F(7, 10), F(3, 5), F(1, 2), F(2, 5)]
    vr_s = [x + F(1, 20) for x in vr_g]
    corr_g = [100] * 6
    corr_s = [20, 40, 60, 100, 140, 180]
    print(f"  VRcond (weights = correct counts): general "
          f"{pct(weighted_mean(vr_g, corr_g))} vs specialist(+5pt/task) "
          f"{pct(weighted_mean(vr_s, corr_s))}")


def table7_prompt_and_absent():
    print("== 7. Prompting sign census + absent-correct-option scoring ==")
    w = [F(3, 10), F(1, 4), F(1, 5), F(1, 10), F(1, 10), F(1, 20)]
    g = [F(8, 100), F(6, 100), F(5, 100), F(4, 100), F(3, 100), F(2, 100)]
    r = prompt_sign_census(w, g)
    print(f"  64 sign patterns: aggregate gain > 0 in {r['agg_pos']}, "
          f"aggregate > 0 while majority of tasks lose: "
          f"{r['agg_pos_majority_neg']}, aggregate < 0 while majority gain: "
          f"{r['agg_neg_majority_pos']}")
    print(f"  absent option: X abstains 80% -> strict {pct(absent_option_score(F(4, 5)))}; "
          f"Y abstains 40% -> strict {pct(absent_option_score(F(2, 5)))}, "
          f"with 3/4 partial credit for a plausible distractor "
          f"{pct(absent_option_score(F(2, 5), F(3, 4)))} (ranking flips)")


def table8_composite():
    print("== 8. Composite score acc + lambda*resistance: flip thresholds ==")
    lam = composite_flip_threshold(F(80, 100), F(50, 100), F(85, 100), F(30, 100))
    print(f"  general (acc 80%, res 50%) vs specialist (acc 85%, res 30%): "
          f"ranking flips at lambda = {lam} = {float(lam)}")
    th = tradeoff_census()
    le1 = sum(1 for x in th if x <= 1)
    print(f"  grid census: {len(th)} trade-off pairs, {le1} "
          f"({pct(F(le1, len(th)))}) flip at lambda <= 1, "
          f"median lambda = {th[len(th) // 2]}")


if __name__ == "__main__":
    table1_archetypes()
    table2_census_same_accuracy()
    table3_pattern_range()
    table4_definition_reversals()
    table5_chance_and_n()
    table6_simpson()
    table7_prompt_and_absent()
    table8_composite()
