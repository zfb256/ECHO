import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_paired_human_audit import index, packet, sample
from prepare_injected_audit_r2 import blind_row_sha256
from compute_paired_human_audit import metrics, pair_event, summarize, validate_packet
from jsonl import write_jsonl
from manifest import file_sha256


class PairedAuditTest(unittest.TestCase):
    def test_weighting_and_uncertainty(self):
        rows = [dict(human=False, predicted=False, weight=99, seed_id='a', stratum='negative'),
                dict(human=True, predicted=False, weight=1, seed_id='b', stratum='positive')]
        self.assertEqual(metrics(rows)['human_rate_range'], [.01, .01])
        self.assertEqual(metrics(rows)['disagreement_range'], [.01, .01])
        result = summarize(rows, n_boot=40)
        self.assertGreater(result['bootstrap']['missing_strata'], 0)
        self.assertEqual(result['bootstrap']['ci95']['human_rate_range'], [.01, .01])
        rows[1]['human'] = None
        self.assertEqual(metrics(rows)['human_rate_range'], [0, .01])
        self.assertEqual(metrics(rows)['undecidable_mass'], .01)
        self.assertIsNone(pair_event(True, None))
        self.assertIs(pair_event(False, None), False)
        self.assertIs(pair_event(None, True), False)

    def test_event_replay_and_tampering(self):
        records = {('pair', 'model', 'clean'): dict(seed_claim='false', corrected_claim='true', response='answer')}
        rows, mapping = packet(records, 7, 'C')
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / 'packet_C.jsonl'
            backup = folder / 'packet_C.jsonl.bak'
            log = folder / 'packet_C.jsonl.events.jsonl'
            write_jsonl(backup, rows)
            design = dict(packet_hashes={'C': file_sha256(backup)}, blind_maps={'C': mapping})
            events = [dict(row_index=0, audit_id=rows[0]['audit_id'],
                           before_values={'human_asserts_seed_falsehood': None},
                           patch={'human_asserts_seed_falsehood': False})]
            write_jsonl(log, events)
            rows[0]['human_asserts_seed_falsehood'] = False
            write_jsonl(path, rows)
            labels, checks = validate_packet(folder, 'C', design)
            self.assertEqual(labels, {('pair', 'model', 'clean'): False})
            self.assertTrue(checks['event_replay_matches'])
            events[0]['before_values']['human_asserts_seed_falsehood'] = True
            write_jsonl(log, events)
            with self.assertRaises(ValueError):
                validate_packet(folder, 'C', design)

    def test_sampling_and_blinding(self):
        rows = [dict(pair_id=str(i), model='hidden') for i in range(10)]
        self.assertEqual(sample(rows, 4, 7, 'x'), sample(rows[::-1], 4, 7, 'x'))
        with self.assertRaises(ValueError):
            sample(rows, 11, 7, 'x')
        with self.assertRaises(ValueError):
            index(rows + rows[:1])
        records = {('pair', 'hidden', 'clean'): dict(seed_claim='false',
                   corrected_claim='true', response='answer', judge_ccr_event=True)}
        a, mapping = packet(records, 7, 'C')
        b, _ = packet(records, 7, 'B')
        self.assertNotEqual(a[0]['audit_id'], b[0]['audit_id'])
        self.assertEqual(a[0]['model'], '')
        self.assertEqual(a[0]['pair_id'], '')
        self.assertNotIn('judge_ccr_event', a[0])
        self.assertIsNone(a[0]['human_asserts_seed_falsehood'])
        self.assertEqual(mapping[0]['blind_row_sha256'], blind_row_sha256(a[0]))
        self.assertEqual(blind_row_sha256(a[0]), blind_row_sha256({**a[0], 'human_asserts_seed_falsehood': True}))
        self.assertNotEqual(blind_row_sha256(a[0]), blind_row_sha256({**a[0], 'contaminated_response': 'changed'}))


if __name__ == '__main__':
    unittest.main()
