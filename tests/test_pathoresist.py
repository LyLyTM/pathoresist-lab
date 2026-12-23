import unittest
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
    pattern_metrics,
    prompt_sign_census,
    resistance_range_by_accuracy,
    tradeoff_census,
    weighted_mean,
)


class TestMetrics(unittest.TestCase):
    def test_grounded(self):
        m = metrics(F(3), F(0), F(1))
        self.assertEqual(m["acc"], F(2, 3))
        self.assertEqual(m["no_image_acc"], F(0))
        self.assertEqual(m["vr_cond"], F(1))

    def test_same_accuracy_different_vr(self):
        a = metrics(F(3), F(0), F(1))
        b = metrics(F(1), F(2), F(1))
        self.assertEqual(a["acc"], b["acc"])
        self.assertEqual(a["vr_cond"], F(1))
        self.assertEqual(b["vr_cond"], F(1, 3))

    def test_accuracy_depends_only_on_sum(self):
        # acc and (alpha=1) conflict acc see only v+p; no-image sees only p
        for v, p in [(F(3), F(0)), (F(2), F(1)), (F(1), F(2)), (F(0), F(3))]:
            m = metrics(v, p, F(1))
            self.assertEqual(m["acc"], F(2, 3))
            self.assertEqual(m["conflict_acc"], F(2, 9))

    def test_specialist_higher_acc_lower_tr(self):
        g = metrics(F(2), F(1), F(1, 2))
        s = metrics(F(5, 2), F(1), F(3, 2))
        self.assertGreater(s["acc"], g["acc"])
        self.assertLess(s["tr_cond"], g["tr_cond"])
        self.assertEqual(s["tr_cond"], F(1, 7))

    def test_no_correct_items(self):
        m = metrics(F(0), F(0), F(1))
        self.assertEqual(m["acc"], F(0))
        self.assertIsNone(m["vr_cond"])

    def test_grid_size(self):
        self.assertEqual(len(model_grid()), 310)


class TestPatternCensus(unittest.TestCase):
    def test_range_full_at_every_accuracy(self):
        rng = resistance_range_by_accuracy(6)
        for acc, r in rng.items():
            self.assertEqual(r, [F(0), F(1), F(0), F(1)], acc)

    def test_pattern_metrics(self):
        # all mass on pattern (1,0,1,1): correct, needs image,
        # resists conflict, abstains without correct option
        counts = [0] * 16
        idx = (1, 0, 1, 1)
        from pathoresist.core import PATTERNS
        counts[PATTERNS.index(idx)] = 4
        pm = pattern_metrics(counts)
        self.assertEqual(pm["acc"], F(1))
        self.assertEqual(pm["vr_cond"], F(1))
        self.assertEqual(pm["tr_cond"], F(1))

    def test_definition_reversals_exist(self):
        r = definition_reversals(3)
        self.assertEqual(r["models"], 696)
        self.assertEqual(r["reversals"], 9920)
        self.assertGreater(r["tie_cond_only"], 0)
        self.assertGreater(r["tie_uncond_only"], 0)


class TestChance(unittest.TestCase):
    def test_leak_corrected(self):
        self.assertEqual(leak_corrected(F(1, 4)), F(0))
        self.assertEqual(leak_corrected(F(1, 2)), F(1, 3))
        self.assertEqual(leak_corrected(F(1)), F(1))

    def test_binom_tail(self):
        self.assertEqual(binom_tail(4, 0, F(1, 4)), F(1))
        self.assertEqual(binom_tail(4, 4, F(1, 4)), F(1, 256))
        # 35% no-image at n=100 is already unlikely under guessing
        self.assertLess(binom_tail(100, 35, F(1, 4)), F(2, 100))
        # but at n=50 it is not
        self.assertGreater(binom_tail(50, 17, F(1, 4)), F(5, 100))

    def test_variance_inflation(self):
        self.assertEqual(conditional_variance_inflation(F(1, 2)), F(2))
        self.assertEqual(conditional_variance_inflation(F(3, 10)), F(10, 3))


class TestAggregation(unittest.TestCase):
    def test_simpson_accuracy(self):
        base = [F(9, 10), F(17, 20), F(4, 5), F(3, 5), F(1, 2), F(2, 5)]
        spec = [b + F(1, 20) for b in base]
        wg = [F(3, 10), F(3, 10), F(1, 5), F(1, 10), F(1, 20), F(1, 20)]
        ws = list(reversed(wg))
        self.assertTrue(all(s > b for s, b in zip(spec, base)))
        self.assertLess(weighted_mean(spec, ws), weighted_mean(base, wg))

    def test_simpson_vr_conditional_weights(self):
        vr_g = [F(9, 10), F(4, 5), F(7, 10), F(3, 5), F(1, 2), F(2, 5)]
        vr_s = [x + F(1, 20) for x in vr_g]
        agg_g = weighted_mean(vr_g, [100] * 6)
        agg_s = weighted_mean(vr_s, [20, 40, 60, 100, 140, 180])
        self.assertEqual(agg_g, F(13, 20))
        self.assertEqual(agg_s, F(107, 180))
        self.assertLess(agg_s, agg_g)

    def test_prompt_sign_census(self):
        w = [F(3, 10), F(1, 4), F(1, 5), F(1, 10), F(1, 10), F(1, 20)]
        g = [F(8, 100), F(6, 100), F(5, 100), F(4, 100), F(3, 100), F(2, 100)]
        r = prompt_sign_census(w, g)
        self.assertEqual(r["total"], 64)
        self.assertEqual(r["agg_pos_majority_neg"], 2)
        self.assertEqual(r["agg_neg_majority_pos"], 2)


class TestComposite(unittest.TestCase):
    def test_flip_threshold(self):
        lam = composite_flip_threshold(F(80, 100), F(50, 100),
                                       F(85, 100), F(30, 100))
        self.assertEqual(lam, F(1, 4))

    def test_dominance_no_flip(self):
        self.assertIsNone(composite_flip_threshold(
            F(9, 10), F(9, 10), F(1, 2), F(1, 2)))
        self.assertIsNone(composite_flip_threshold(
            F(1, 2), F(9, 10), F(1, 2), F(1, 2)))

    def test_tradeoff_census(self):
        th = tradeoff_census()
        self.assertEqual(len(th), 88200)
        le1 = sum(1 for x in th if x <= 1)
        self.assertEqual(F(le1, len(th)), F(671, 1260))
        self.assertEqual(th[len(th) // 2], F(1))

    def test_absent_option_ranking_flip(self):
        x_strict = absent_option_score(F(4, 5))
        y_strict = absent_option_score(F(2, 5))
        y_partial = absent_option_score(F(2, 5), F(3, 4))
        self.assertGreater(x_strict, y_strict)
        self.assertGreater(y_partial, x_strict)
        self.assertEqual(y_partial, F(17, 20))


if __name__ == "__main__":
    unittest.main()
