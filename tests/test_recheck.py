"""Tests for calibration-card policies and monitoring-meter recheck orders."""
from fractions import Fraction
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time
import unittest

from service.application import Application
from service.domain import calibration, recheck, strategy, workflow
from service.errors import ServiceError
from tests.test_operator import OperatorSetup

DEFAULT_CARD = dict(calibration.DEFAULT_CARD)
CELLS = [3800, 3810, 3805, 3800]          # sum = 15215
GREEN_TOTAL = sum(CELLS)                  # residual 0 -> green
RED_TOTAL = sum(CELLS) + 41               # residual 41 mV -> red (门槛 40)


def frame_payload(color):
    return {'full_wh': 520, 'available_wh': 450, 'reserve_wh': 20,
            'pack_mv': RED_TOTAL if color == 'red' else GREEN_TOTAL,
            'cell_mv': list(CELLS), 'plug': 't4'}


def walk_policy(policy, sequence):
    """Follow a lamp bit sequence until the policy tree terminates."""
    reds = 0
    for depth, bit in enumerate(sequence, 1):
        reds += bit
        state = f'{depth}:{reds}'
        if state in policy:
            advice = policy[state]
            if advice in calibration.TERMINAL:
                return advice, depth
    raise AssertionError(f'policy never terminates on {sequence}')


def path_probability(sequence, red_pct):
    probability = Fraction(1)
    p_red = Fraction(red_pct, 100)
    for bit in sequence:
        probability *= p_red if bit else 1 - p_red
    return probability


class RecheckApp:
    def __init__(self, testcase):
        directory = TemporaryDirectory()
        testcase.addCleanup(directory.cleanup)
        self.app = Application(Path(directory.name) / 'recheck.sqlite3',
                               workflow.configure, workflow.ACTIONS, workflow.REPLAY_ACTIONS)

    def __call__(self, action, data, request_id=None):
        return self.app.dispatch(action, data, request_id)[0]


def default_card_params(card='bench-default'):
    return {'card': card, 'at': 1,
            **{k: v for k, v in DEFAULT_CARD.items() if k != 'card'}}


class CalibrationPolicyTests(unittest.TestCase):
    def setUp(self):
        self.params = {k: v for k, v in DEFAULT_CARD.items() if k != 'card'}
        self.card = calibration.build_card(**self.params)
        self.root = self.card['root']

    def test_default_card_promises_are_exact_fractions_inside_caps(self):
        self.assertEqual(self.root.alpha, Fraction(7, 64))       # 10.9375% <= 17%
        self.assertEqual(self.root.beta, Fraction(19, 64))       # 29.6875% <= 31%
        self.assertEqual(self.root.good_reads, Fraction(23, 16))  # 好表平均占台 1.4375 次
        self.assertEqual(calibration.expected_reads(self.root, Fraction(3, 4)),
                         Fraction(31, 16))
        self.assertTrue(self.root.alpha <= Fraction(17, 100))
        self.assertTrue(self.root.beta <= Fraction(31, 100))

    def test_last_reading_always_concludes(self):
        for reds in range(4):
            state = f'3:{reds}'
            if state in self.card['policy']:       # 不可达状态不会写进策略
                self.assertIn(self.card['policy'][state], calibration.TERMINAL)

    def test_reachable_terminal_states_cover_all_paths(self):
        # 每条三灯路径都必须在策略树里走到一个终态。
        from itertools import product
        for sequence in product((0, 1), repeat=3):
            reds = 0
            advice = None
            for depth, bit in enumerate(sequence, 1):
                reds += bit
                state = f'{depth}:{reds}'
                if state in self.card['policy']:
                    advice = self.card['policy'][state]
                    if advice in calibration.TERMINAL:
                        break
            self.assertIn(advice, calibration.TERMINAL, sequence)

    def test_known_default_policy_paths(self):
        # G 即收工；R 再测；RR 送修；RG/GR 再测后 RGG 收工、RGR 送修。
        self.assertEqual(calibration.advise(self.card['policy'], 1, 0), 'finish')
        self.assertEqual(calibration.advise(self.card['policy'], 1, 1), 'continue')
        self.assertEqual(calibration.advise(self.card['policy'], 2, 2), 'repair')
        self.assertEqual(calibration.advise(self.card['policy'], 2, 1), 'continue')
        self.assertEqual(calibration.advise(self.card['policy'], 3, 1), 'finish')
        self.assertEqual(calibration.advise(self.card['policy'], 3, 2), 'repair')

    def test_red_green_green_and_green_green_red_both_close_good_meter(self):
        # 交班结论相反的旧缺陷：相同计数（一红两绿）必须给出相同最终处置。
        for sequence in ((1, 0, 0), (0, 0, 1), (0, 1, 0)):
            advice, _ = walk_policy(self.card['policy'], sequence)
            self.assertEqual(advice, 'finish', sequence)

    def test_promises_match_full_path_enumeration(self):
        from itertools import product
        alpha = beta = Fraction(0)
        good_reads = Fraction(0)
        for sequence in product((0, 1), repeat=3):
            advice, depth = walk_policy(self.card['policy'], sequence)
            pg = path_probability(sequence, 25)
            pb = path_probability(sequence, 75)
            good_reads += pg * depth
            if advice == 'repair':
                alpha += pg
            else:
                beta += pb
        self.assertEqual((alpha, beta, good_reads),
                         (self.root.alpha, self.root.beta, self.root.good_reads))

    def test_pareto_dominance_helper(self):
        a = calibration.PolicyPoint(Fraction(1, 10), Fraction(2, 10), Fraction(1), 'finish')
        b = calibration.PolicyPoint(Fraction(1, 10), Fraction(3, 10), Fraction(1), 'finish')
        c = calibration.PolicyPoint(Fraction(1, 10), Fraction(2, 10), Fraction(2), 'finish')
        self.assertTrue(calibration.dominates(a, b))
        self.assertTrue(calibration.dominates(a, c))
        self.assertFalse(calibration.dominates(b, a))
        self.assertFalse(calibration.dominates(a, a))

    def test_lexicographic_pick_is_pareto_efficient_on_family_of_cards(self):
        # 对一批可行卡，解必须同时落在限额内且位于 Pareto 前沿（不存在严格更优规则）。
        for good, bad, cap_a, cap_b, depth in (
            (10, 90, 2500, 2500, 4), (20, 80, 3000, 3000, 3),
            (40, 60, 4000, 4000, 4), (5, 95, 2000, 4900, 4),
            (30, 70, 2500, 3500, 3), (45, 55, 4900, 4900, 3)):
            card = calibration.build_card(good, bad, cap_a, cap_b, depth)
            root = card['root']
            self.assertTrue(root.alpha <= Fraction(cap_a, 10_000))
            self.assertTrue(root.beta <= Fraction(cap_b, 10_000))
            frontier = calibration._frontier(Fraction(good, 100), Fraction(bad, 100),
                                              0, 0, depth, {})
            # 被选中的规则位于 Pareto 前沿：前沿上不存在对任一轴严格更优的规则。
            challengers = [point for point in frontier
                           if calibration.dominates(point, root)]
            self.assertEqual(challengers, [], (good, bad, depth))
            self.assertIn(root, frontier)

    def test_card_validation_rejects_bad_parameters(self):
        with self.assertRaises(ValueError):
            calibration.build_card(4, 80, 2000, 2000, 3)        # 好表亮红低于 5%
        with self.assertRaises(ValueError):
            calibration.build_card(80, 80, 2000, 2000, 3)       # 坏表未高于好表
        with self.assertRaises(ValueError):
            calibration.build_card(20, 80, 5000, 2000, 3)       # 误判上限不低于一半
        with self.assertRaises(ValueError):
            calibration.build_card(20, 80, 2000, 2000, 5)       # 超过 4 次
        with self.assertRaises(ValueError):
            calibration.build_card(20.0, 80, 2000, 2000, 3)     # 非整数百分点

    def test_infeasible_card_is_rejected(self):
        # 1 次读数、好表 90% 亮红时，任何规则都守不住 10% 的误修上限。
        with self.assertRaises(calibration.CardInfeasible):
            calibration.build_card(90, 95, 1000, 4900, 1)

    def test_one_read_cards(self):
        # 单次读数只能按该灯直接定案；两张可行的一读卡验证终态完整性。
        for good, bad in ((25, 75), (5, 95)):
            card = calibration.build_card(good, bad, 4900, 4900, 1)
            self.assertIn(card['policy']['1:0'], calibration.TERMINAL)
            self.assertIn(card['policy']['1:1'], calibration.TERMINAL)


class RecheckOrderLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.run = RecheckApp(self)
        self.run('register-calibration-card', default_card_params())
        self.run('bind-bay-sensor', {'scope': 'dock-a', 'key': 'meter-7',
                                     'expected_generation': 0, 'at': 100})

    def open(self, order='ro-1', at=110, card='bench-default'):
        return self.run('open-recheck-order', {'order': order, 'scope': 'dock-a',
                                                'meter': 'meter-7', 'card': card, 'at': at})

    def send(self, order, seq, color, at, request_id=None):
        return self.run('import-recheck-reading',
                        {'order': order, 'frame_seq': seq, 'at': at, 'schema': 2,
                         'payload': frame_payload(color)}, request_id)

    def test_open_order_writes_promises_and_only_sees_post_open_frames(self):
        opened = self.open()
        self.assertEqual(opened['status'], 'open')
        self.assertEqual(opened['generation'], 1)
        self.assertEqual(opened['promises']['false_repair']['numerator'], 7)
        with self.assertRaises(ServiceError) as raised:
            self.send('ro-1', 1, 'green', 110)          # 与开单同时，不算新帧
        self.assertEqual(raised.exception.code, 'frame_before_order')
        with self.assertRaises(ServiceError) as raised:
            self.send('ro-1', 1, 'green', 105)
        self.assertEqual(raised.exception.code, 'frame_before_order')

    def test_full_green_run_finishes_on_first_frame(self):
        self.open()
        first = self.send('ro-1', 1, 'green', 120)
        self.assertEqual((first['advice'], first['status'], first['disposition']),
                         ('finish', 'finished', 'finish'))
        with self.assertRaises(ServiceError) as raised:
            self.send('ro-1', 2, 'green', 130)
        self.assertEqual(raised.exception.code, 'order_closed')

    def test_red_then_two_greens_finishes_on_third(self):
        self.open()
        self.assertEqual(self.send('ro-1', 1, 'red', 120)['advice'], 'continue')
        self.assertEqual(self.send('ro-1', 2, 'green', 130)['advice'], 'continue')
        third = self.send('ro-1', 3, 'green', 140)
        self.assertEqual((third['advice'], third['status'], third['disposition']),
                         ('finish', 'finished', 'finish'))
        view = self.run('read-recheck-order', {'order': 'ro-1'})
        self.assertEqual(view['lamp_sequence'], ['red', 'green', 'green'])
        self.assertEqual(view['reads'], 3)

    def test_two_reds_repair_and_suspend_recommendation_even_if_green_later(self):
        self.open()
        self.send('ro-1', 1, 'red', 120)
        second = self.send('ro-1', 2, 'red', 130)
        self.assertEqual((second['advice'], second['status']), ('repair', 'repair'))
        with self.run.app.storage.connection() as db:
            suspensions = recheck.suspended_pairs(db, 'dock-a')
        self.assertEqual(suspensions, [{'meter': 'meter-7', 'generation': 1,
                                        'order_id': 'ro-1', 'suspended_at': 130}])
        # 已送修的单不再收帧，迟到绿帧无法恢复荐仓。
        with self.assertRaises(ServiceError) as raised:
            self.send('ro-1', 3, 'green', 140)
        self.assertEqual(raised.exception.code, 'order_closed')
        with self.run.app.storage.connection() as db:
            self.assertEqual(len(recheck.suspended_pairs(db, 'dock-a')), 1)

    def test_same_card_and_same_colour_sequence_always_advise_identically(self):
        # 两张单挂两块不同的表，相同灯色次序必须得到相同处置。
        self.run('bind-bay-sensor', {'scope': 'dock-a', 'key': 'meter-8',
                                     'expected_generation': 0, 'at': 100})
        self.open('ro-a')
        self.run('open-recheck-order', {'order': 'ro-b', 'scope': 'dock-a',
                                        'meter': 'meter-8', 'card': 'bench-default', 'at': 111})
        sequence = [('red', 1), ('green', 2), ('red', 3)]
        outcomes = []
        for order in ('ro-a', 'ro-b'):
            base = 200 if order == 'ro-a' else 300
            for color, seq in sequence:
                result = self.send(order, seq, color, base + seq * 10)
            outcomes.append(result['disposition'])
        self.assertEqual(outcomes, ['repair', 'repair'])

    def test_legacy_schema_and_invalid_payload_are_rejected(self):
        self.open()
        with self.assertRaises(ServiceError) as raised:
            self.run('import-recheck-reading',
                     {'order': 'ro-1', 'frame_seq': 1, 'at': 120, 'schema': 1,
                      'payload': {'full_wh': 510, 'percent': 65, 'plug': 't4'}})
        self.assertEqual(raised.exception.code, 'legacy_frame_unsupported')
        with self.assertRaises(ServiceError):
            self.run('import-recheck-reading',
                     {'order': 'ro-1', 'frame_seq': 2, 'at': 121, 'schema': 2,
                      'payload': {'full_wh': 520, 'available_wh': 450, 'reserve_wh': 20,
                                  'pack_mv': 15215, 'cell_mv': [3800], 'plug': 't4'}})

    def test_frame_sequence_and_time_must_advance(self):
        self.open()
        self.send('ro-1', 5, 'red', 120)                       # 红：单仍开着
        with self.assertRaises(ServiceError) as raised:
            self.send('ro-1', 4, 'red', 130)
        self.assertEqual(raised.exception.code, 'frame_out_of_order')
        with self.assertRaises(ServiceError) as raised:
            self.send('ro-1', 6, 'red', 119)
        self.assertEqual(raised.exception.code, 'frame_out_of_order')

    def test_only_one_open_order_per_meter_generation(self):
        self.open('ro-1')
        with self.assertRaises(ServiceError) as raised:
            self.open('ro-2', at=112)
        self.assertEqual((raised.exception.status, raised.exception.code),
                         (409, 'open_order_exists'))
        # 前一张单定案后，同代际允许再开新单。
        self.send('ro-1', 1, 'green', 120)
        again = self.open('ro-2', at=121)
        self.assertEqual(again['status'], 'open')

    def test_open_requires_enabled_binding(self):
        with self.assertRaises(ServiceError) as raised:
            self.run('open-recheck-order', {'order': 'ro-x', 'scope': 'dock-a',
                                            'meter': 'meter-9', 'card': 'bench-default', 'at': 110})
        self.assertEqual(raised.exception.code, 'meter_not_bound')

    def test_unknown_and_immutable_cards(self):
        with self.assertRaises(ServiceError) as raised:
            self.run('open-recheck-order', {'order': 'ro-z', 'scope': 'dock-a',
                                            'meter': 'meter-7', 'card': 'missing', 'at': 110})
        self.assertEqual(raised.exception.code, 'unknown_card')
        changed = default_card_params()
        changed['false_repair_cap_bp'] = 1500
        with self.assertRaises(ServiceError) as raised:
            self.run('register-calibration-card', changed)
        self.assertEqual(raised.exception.code, 'card_changed')
        reused = self.run('register-calibration-card', default_card_params())
        self.assertTrue(reused['reused'])

    def test_infeasible_card_registration_returns_422(self):
        with self.assertRaises(ServiceError) as raised:
            self.run('register-calibration-card',
                     {'card': 'hopeless', 'good_red_pct': 90, 'bad_red_pct': 95,
                      'false_repair_cap_bp': 1000, 'false_close_cap_bp': 4900, 'max_reads': 1, 'at': 1})
        self.assertEqual((raised.exception.status, raised.exception.code), (422, 'card_infeasible'))

    def test_reread_without_new_frame_keeps_everything_unchanged(self):
        self.open()
        self.send('ro-1', 1, 'red', 120)
        before = self.run('read-recheck-order', {'order': 'ro-1'})
        after = self.run('read-recheck-order', {'order': 'ro-1'})
        self.assertEqual(before, after)


class RepairSignoffTests(unittest.TestCase):
    def setUp(self):
        self.run = RecheckApp(self)
        self.run('register-calibration-card', default_card_params())
        self.run('bind-bay-sensor', {'scope': 'dock-a', 'key': 'm1',
                                     'expected_generation': 0, 'at': 100})
        self.run('open-recheck-order', {'order': 'ro-1', 'scope': 'dock-a',
                                        'meter': 'm1', 'card': 'bench-default', 'at': 110})
        self.run('import-recheck-reading',
                 {'order': 'ro-1', 'frame_seq': 1, 'at': 120, 'schema': 2,
                  'payload': frame_payload('red')})
        self.run('import-recheck-reading',
                 {'order': 'ro-1', 'frame_seq': 2, 'at': 130, 'schema': 2,
                  'payload': frame_payload('red')})

    def send_signoff(self, request_id=None, at=200, crew='repair-north'):
        body, replayed = self.run.app.dispatch(
            'sign-repair-order', {'order': 'ro-1', 'crew': crew, 'at': at}, request_id)
        return body, replayed

    def test_retry_signoff_does_not_dispatch_twice(self):
        first, replayed_first = self.send_signoff(request_id='sign-1')
        self.assertFalse(first['reused'])
        self.assertFalse(replayed_first)
        replay, replayed_again = self.send_signoff(request_id='sign-1')
        self.assertTrue(replayed_again)                  # 同键重放命中回执
        plain_retry, plain_replayed = self.send_signoff()
        self.assertFalse(plain_replayed)
        self.assertTrue(plain_retry['reused'])           # 无键重试由唯一约束去重
        self.assertEqual(plain_retry['signed_at'], 200)
        with self._connection() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM repair_signoff').fetchone()[0], 1)

    def test_finish_order_cannot_be_signed(self):
        self.run('bind-bay-sensor', {'scope': 'dock-a', 'key': 'm2',
                                     'expected_generation': 0, 'at': 100})
        self.run('open-recheck-order', {'order': 'ro-2', 'scope': 'dock-a',
                                        'meter': 'm2', 'card': 'bench-default', 'at': 110})
        self.run('import-recheck-reading',
                 {'order': 'ro-2', 'frame_seq': 1, 'at': 120, 'schema': 2,
                  'payload': frame_payload('green')})
        with self.assertRaises(ServiceError) as raised:
            self.run('sign-repair-order', {'order': 'ro-2', 'crew': 'crew', 'at': 200})
        self.assertEqual(raised.exception.code, 'not_a_repair_order')

    def _connection(self):
        return self.run.app.storage.connection()


class MeterReplacementTests(unittest.TestCase):
    def setUp(self):
        self.run = RecheckApp(self)
        self.run('register-calibration-card', default_card_params())
        self.run('bind-bay-sensor', {'scope': 'dock-a', 'key': 'm1',
                                     'expected_generation': 0, 'at': 100})
        self.run('open-recheck-order', {'order': 'ro-1', 'scope': 'dock-a',
                                        'meter': 'm1', 'card': 'bench-default', 'at': 110})
        self.run('import-recheck-reading',
                 {'order': 'ro-1', 'frame_seq': 1, 'at': 120, 'schema': 2,
                  'payload': frame_payload('red')})

    def test_replacement_halts_open_order_and_late_old_frames_cannot_conclude(self):
        result = self.run('bind-bay-sensor', {'scope': 'dock-a', 'key': 'm1',
                                              'expected_generation': 1, 'at': 150})
        self.assertEqual(result['halted_orders'], ['ro-1'])
        view = self.run('read-recheck-order', {'order': 'ro-1'})
        self.assertEqual((view['status'], view['halt_reason'], view['halted_at']),
                         ('halted', 'meter_replaced', 150))
        with self.assertRaises(ServiceError) as raised:
            self.run('import-recheck-reading',
                     {'order': 'ro-1', 'frame_seq': 2, 'at': 160, 'schema': 2,
                      'payload': frame_payload('red')})
        self.assertEqual(raised.exception.code, 'order_closed')

    def test_new_generation_runs_its_own_order_and_halted_order_skips_estimate(self):
        self.run('bind-bay-sensor', {'scope': 'dock-a', 'key': 'm1',
                                     'expected_generation': 1, 'at': 150})
        self.run('open-recheck-order', {'order': 'ro-2', 'scope': 'dock-a',
                                        'meter': 'm1', 'card': 'bench-default', 'at': 160})
        self.run('import-recheck-reading',
                 {'order': 'ro-2', 'frame_seq': 1, 'at': 170, 'schema': 2,
                  'payload': frame_payload('green')})
        estimate = self.run('recheck-shift-estimate',
                            {'scope': 'dock-a', 'card': 'bench-default'})
        self.assertEqual((estimate['finalized'], estimate['excluded_halted']), (1, 1))
        self.assertEqual(estimate['finish_count'], 1)

    def test_repair_before_replacement_stays_signable_and_identifies_generation(self):
        self.run('import-recheck-reading',
                 {'order': 'ro-1', 'frame_seq': 2, 'at': 130, 'schema': 2,
                  'payload': frame_payload('red')})
        self.run('bind-bay-sensor', {'scope': 'dock-a', 'key': 'm1',
                                     'expected_generation': 1, 'at': 150})
        signoff = self.run('sign-repair-order', {'order': 'ro-1', 'crew': 'crew', 'at': 180})
        self.assertFalse(signoff['reused'])
        view = self.run('read-recheck-order', {'order': 'ro-1'})
        self.assertEqual((view['generation'], view['disposition'], view['lamp_sequence']),
                         (1, 'repair', ['red', 'red']))
        self.assertIsNotNone(view['signed_off'])


class ShiftEstimatorTests(unittest.TestCase):
    CARD_PARAMS = {'card': 'est-card', 'good_red_pct': 30, 'bad_red_pct': 70,
                   'false_repair_cap_bp': 2500, 'false_close_cap_bp': 3000,
                   'max_reads': 4, 'at': 1}

    def setUp(self):
        self.built = calibration.build_card(
            self.CARD_PARAMS['good_red_pct'], self.CARD_PARAMS['bad_red_pct'],
            self.CARD_PARAMS['false_repair_cap_bp'], self.CARD_PARAMS['false_close_cap_bp'],
            self.CARD_PARAMS['max_reads'])
        self.alpha = self.built['root'].alpha
        self.beta = self.built['root'].beta

    def _terminal_rates(self, good_pct, bad_pct):
        """Exact P(repair) and P(finish) by enumerating every lamp path."""
        from itertools import product
        rates = {}
        for label, pct in (('good', good_pct), ('bad', bad_pct)):
            repair = finish = Fraction(0)
            for sequence in product((0, 1), repeat=self.CARD_PARAMS['max_reads']):
                advice, _ = walk_policy(self.built['policy'], sequence)
                probability = path_probability(sequence, pct)
                if advice == calibration.REPAIR:
                    repair += probability
                else:
                    finish += probability
            rates[label] = (repair, finish)
        return rates

    def test_enumerated_rates_match_card_promises(self):
        rates = self._terminal_rates(self.CARD_PARAMS['good_red_pct'],
                                     self.CARD_PARAMS['bad_red_pct'])
        self.assertEqual(rates['good'][0], self.alpha)
        self.assertEqual(rates['bad'][1], self.beta)
        self.assertEqual(rates['good'][0] + rates['good'][1], 1)
        self.assertEqual(rates['bad'][0] + rates['bad'][1], 1)

    def test_estimate_is_exactly_unbiased_for_every_proportion(self):
        # 无论真实失准比例 pi 是多少，E[估数] 必须恰好等于 pi（长期平均偏差为 0）。
        proportions = [Fraction(k, 10) for k in range(11)] + [
            Fraction(1, 7), Fraction(2, 3), Fraction(99, 100)]
        for pi in proportions:
            expected_repair_rate = (1 - pi) * self.alpha + pi * (1 - self.beta)
            estimate = (expected_repair_rate - self.alpha) / (1 - self.alpha - self.beta)
            self.assertEqual(estimate, pi)

    def test_estimator_formula_and_unclamped_outputs(self):
        alpha, beta = self.alpha, self.beta
        estimate = calibration.prevalence_estimate(alpha, beta, repair_count=0, finish_count=10)
        expected = -alpha / (1 - alpha - beta)
        self.assertEqual(estimate, expected)
        self.assertLess(float(estimate), 0)                 # 出现负数照实给
        self.assertLess(calibration.fraction_value(estimate)['value'], 0)
        all_repair = calibration.prevalence_estimate(alpha, beta, 10, 0)
        self.assertGreater(float(all_repair), 1)            # 超过十成也照实给
        self.assertIsNone(calibration.prevalence_estimate(alpha, beta, 0, 0))

    def test_shift_endpoint_is_stable_without_new_readings_and_excludes_nothing_open(self):
        run = RecheckApp(self)
        run('register-calibration-card', self.CARD_PARAMS)
        rng = random.Random(7)
        for index in range(16):
            is_bad = index % 3 == 0
            run('bind-bay-sensor', {'scope': 'dock', 'key': f'm-{index}',
                                    'expected_generation': 0, 'at': 100})
            run('open-recheck-order', {'order': f'ro-{index}', 'scope': 'dock',
                                       'meter': f'm-{index}', 'card': 'est-card', 'at': 110})
            p_red = self.CARD_PARAMS['bad_red_pct'] if is_bad else self.CARD_PARAMS['good_red_pct']
            reds = 0
            for depth in range(1, self.CARD_PARAMS['max_reads'] + 1):
                red = rng.randrange(100) < p_red
                reds += red
                result = run('import-recheck-reading',
                             {'order': f'ro-{index}', 'frame_seq': depth, 'at': 110 + depth,
                              'schema': 2, 'payload': frame_payload('red' if red else 'green')})
                if result['disposition'] is not None:
                    break
        first = run('recheck-shift-estimate', {'scope': 'dock', 'card': 'est-card'})
        second = run('recheck-shift-estimate', {'scope': 'dock', 'card': 'est-card'})
        self.assertEqual(first, second)                     # 读数没增加，估数保持原值
        self.assertEqual(first['finalized'], 16)
        self.assertEqual(first['repair_count'] + first['finish_count'], 16)
        self.assertEqual(first['false_repair_probability']['numerator'], self.alpha.numerator)
        self.assertEqual(first['false_close_probability']['numerator'], self.beta.numerator)
        self.assertIn('value', first['estimate'])


class RecommendationIntegrationTests(OperatorSetup, unittest.TestCase):
    def setUp(self):
        self.start()
        self.prepare()
        self.feed()
        self.scope = self.request['scope']
        self.meter = self.alternate
        self.invoke('register-calibration-card', default_card_params('bench-default'))

    def test_repaired_meter_is_withdrawn_from_recommendations_until_replaced(self):
        # 辅助仓只给了旧协议帧，补一帧新协议有效帧，让它在智能仓被暂停后仍可推荐。
        assisted_payload = {'full_wh': 510, 'available_wh': 300, 'reserve_wh': 15,
                            'pack_mv': 15200, 'cell_mv': [3800, 3800, 3800, 3800],
                            'plug': self.stage['entries'][0]['plug']}
        self.invoke('import-bay-telemetry',
                    {'scope': self.scope, 'key': self.base, 'generation': 1, 'sequence': 2,
                     'at': 128, 'schema': 2, 'payload': assisted_payload})
        chosen_before = self.invoke('decide', self.request)
        self.assertEqual(chosen_before['selected'], self.meter)
        self.invoke('open-recheck-order', {'order': 'int-1', 'scope': self.scope,
                                           'meter': self.meter, 'card': 'bench-default', 'at': 120})
        for seq, color, at in ((1, 'red', 130), (2, 'red', 140)):
            self.invoke('import-recheck-reading',
                        {'order': 'int-1', 'frame_seq': seq, 'at': at, 'schema': 2,
                         'payload': frame_payload(color)})
        # 决策时刻保持在辅助仓新帧的 TTL（90 秒）窗口内。
        decision_request = {**self.request, 'at': 145, 'receipt': 'result-2'}
        after = self.invoke('decide', decision_request)
        self.assertEqual(after['selected'], self.base)
        self.assertEqual(after['sources'][self.meter]['state'], 'withdrawn')
        diagnosis = self.invoke('diagnose-current-inputs', decision_request)
        finding = next(row for row in diagnosis['findings'] if row['key'] == self.meter)
        self.assertEqual(finding['causes'], ['meter_withdrawn_for_repair'])
        # 送修后即使下一帧转绿，也仍然暂停荐仓（辅助仓不受影响）。
        self.invoke('import-bay-telemetry',
                    {**self.frames[1], 'generation': 1, 'sequence': 2, 'at': 155})
        still = self.invoke('decide', {**self.request, 'at': 158, 'receipt': 'result-2b'})
        self.assertNotEqual(still['selected'], self.meter)
        self.assertEqual(still['sources'][self.meter]['state'], 'withdrawn')
        # 换上新一代表：按自己的读数荐仓，旧表的暂停不牵连新表。
        self.invoke('bind-bay-sensor', {'scope': self.scope, 'key': self.meter,
                                        'expected_generation': 1, 'at': 160})
        self.invoke('import-bay-telemetry',
                    {**self.frames[1], 'generation': 2, 'sequence': 1, 'at': 170})
        replaced = self.invoke('decide', {**self.request, 'at': 180, 'receipt': 'result-3'})
        self.assertEqual(replaced['selected'], self.meter)


class PerformanceContractTests(unittest.TestCase):
    def test_p95_frame_to_disposition_under_80ms_for_100_three_read_orders(self):
        run = RecheckApp(self)
        run('register-calibration-card', default_card_params())
        latencies = []
        for index in range(100):
            scope = f'dock-{index // 10}'
            meter = f'meter-{index}'
            run('bind-bay-sensor', {'scope': scope, 'key': meter,
                                    'expected_generation': 0, 'at': 100})
            run('open-recheck-order', {'order': f'ro-{index}', 'scope': scope,
                                       'meter': meter, 'card': 'bench-default', 'at': 110})
            # RGR：前两帧都不定案，第三帧才查到处置，覆盖最深的处理路径。
            for seq, color in ((1, 'red'), (2, 'green'), (3, 'red')):
                start = time.perf_counter()
                run('import-recheck-reading',
                    {'order': f'ro-{index}', 'frame_seq': seq, 'at': 120 + seq,
                     'schema': 2, 'payload': frame_payload(color)})
                latencies.append((time.perf_counter() - start) * 1000)
            self.assertEqual(run('read-recheck-order', {'order': f'ro-{index}'})['disposition'],
                             'repair')
        ordered = sorted(latencies)
        p95 = ordered[round(0.95 * len(ordered)) - 1]
        self.assertLess(p95, 80, f'p95={p95:.2f}ms')


if __name__ == '__main__':
    unittest.main()
