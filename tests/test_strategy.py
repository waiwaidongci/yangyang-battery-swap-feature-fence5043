from copy import deepcopy
import unittest

from service.domain import strategy
from tests.test_operator import OperatorSetup
from tests import FIXTURE_DIRECTORY
import json


class StrategyTests(OperatorSetup, unittest.TestCase):
    def setUp(self):
        self.start()
        self.dataset = self.preview_data()

    def test_preview_has_concrete_live_candidate(self):
        proof = strategy.preview(self.dataset)
        self.assertEqual(proof['results'][0]['key'], self.alternate)
        self.assertEqual(proof['states'][self.alternate], 'fresh')

    def test_dirty_frame_explicitly_degrades_only_the_affected_source(self):
        dirty = deepcopy(self.dataset)
        dirty['entries'][1]['frame']['schema'] = 77
        proof = strategy.preview(dirty)
        self.assertEqual(proof['states'][self.alternate], 'invalid')
        self.assertEqual(proof['results'][0]['key'], self.base)

    def test_preview_rejects_duplicate_candidate(self):
        repeated = [self.dataset['entries'][0]] * 2
        with self.assertRaises(ValueError):
            strategy.preview({**self.dataset, 'entries': repeated})

    def test_release_threshold_rejects_out_of_range_basis_points(self):
        with self.assertRaises(ValueError):
            strategy.preview({**self.dataset, 'holdout_bp': 10_001})

    def test_publication_labels_are_canonical_unicode(self):
        record = {**self.dataset['entries'][0], 'label': '　ＦＯＯ   Bar  '}
        self.assertEqual(strategy.option(record)['label'], 'foo bar')

    def test_live_frame_diagnosis_uses_project_specific_conservation(self):
        values = json.loads((FIXTURE_DIRECTORY / 'operator-inputs.json').read_text())
        self.prepare()
        self.feed()
        frame = self.frames[1]
        changed = {**frame, 'sequence': 2, 'at': 105, 'payload': {**frame['payload'], **values['disagreement']}}
        self.invoke('observe', changed)
        result = self.invoke('diagnose-current-inputs', self.request)
        self.assertEqual(result['violations'], 1)
        source, = result['findings']
        self.assertEqual(source['causes'], [values['expected_cause']])
        self.assertEqual((source['key'], source['observed_at'], source['sequence']), (self.alternate, 105, 2))
        self.invoke('observe', {**frame, 'sequence': 3, 'at': 108})
        restored = self.invoke('diagnose-current-inputs', self.request)
        self.assertEqual(restored['violations'], 0)

    def test_series_voltage_rounding_at_forty_millivolts(self):
        alt = self.dataset['entries'][1]['frame']['payload']
        alt['pack_mv'] += 40
        self.assertEqual(strategy.preview(self.dataset)['results'][0]['key'], self.alternate)
        alt['pack_mv'] += 1
        self.assertEqual(strategy.preview(self.dataset)['results'][0]['key'], self.base)

    def test_legacy_charge_disables_unstaffed_bay(self):
        self.dataset['entries'][1]['frame'] = deepcopy(self.dataset['entries'][0]['frame'])
        self.assertEqual([x['key'] for x in strategy.preview(self.dataset)['results']], [self.base])

    def test_cell_delta_filters_a_pack_even_when_total_agrees(self):
        cells = self.dataset['entries'][1]['frame']['payload']['cell_mv']
        cells[0] -= 70
        cells[1] += 70
        self.assertEqual(strategy.preview(self.dataset)['results'][0]['key'], self.base)

    def test_net_energy_applies_reserve_before_evaluating_range(self):
        self.dataset['context']['min_wh'] = 431
        self.assertEqual(strategy.preview(self.dataset)['results'], [])
