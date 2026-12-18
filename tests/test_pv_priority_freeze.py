"""The execution gate rejects stale source, design and failed preflight."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pv_priority as entry


class FreezeTests(unittest.TestCase):
    def fixtures(self,t):
        protocol=t/'protocol.json';matrix=t/'matrix.csv';preflight=t/'preflight.json'
        protocol.write_text('{}');matrix.write_text('row_id\nx\n')
        stages=[]
        for name in ('release_integrity','all_unit_tests','legacy_smoke'):
            log=t/(name+'.log');log.write_text('passed\n')
            stages.append(dict(name=name,returncode=0,log_sha256=entry.sha(log)))
        (t/'legacy-smoke').mkdir();(t/'legacy-smoke/metric-reproduction-check.json').write_text('{"passed":true}')
        entry.write(preflight,dict(passed=True,ablation_household_outcomes_observed=False,
            source_and_input_sha256={'src/a':'unchanged'},environment={'test':'fixed'},
            protocol_sha256=entry.sha(protocol),matrix_sha256=entry.sha(matrix),stages=stages,
            legacy_regression=dict(passed=True,tolerance=1e-8)))
        return protocol,matrix,preflight

    def test_fresh_gate_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as name:
            t=Path(name);p,m,c=self.fixtures(t);freeze=t/'freeze.json'
            with patch.object(entry,'design',return_value=({'baseline_release_commit':'baseline'},[])),\
                 patch.object(entry,'snapshot',return_value={'src/a':'unchanged'}),\
                 patch.object(entry,'environment',return_value={'test':'fixed'}):
                entry.freeze(p,m,c,freeze)
                entry.check_freeze(freeze)
                with patch.object(entry,'snapshot',return_value={'src/a':'changed'}):
                    with self.assertRaisesRegex(ValueError,'implementation/input'):entry.check_freeze(freeze)
                with patch.object(entry,'environment',return_value={'test':'changed'}):
                    with self.assertRaisesRegex(ValueError,'environment'):entry.check_freeze(freeze)
                m.write_text('changed\n')
                with self.assertRaisesRegex(ValueError,'asset mismatch'):entry.check_freeze(freeze)

    def test_failed_or_stale_preflight_cannot_freeze(self):
        with tempfile.TemporaryDirectory() as name:
            t=Path(name);p,m,c=self.fixtures(t)
            with patch.object(entry,'design',return_value=({'baseline_release_commit':'baseline'},[])),\
                 patch.object(entry,'snapshot',return_value={'src/a':'unchanged'}),\
                 patch.object(entry,'environment',return_value={'test':'fixed'}):
                report=entry.read(c);report['passed']=False;entry.write(c,report)
                with self.assertRaisesRegex(ValueError,'preflight required'):entry.freeze(p,m,c,t/'freeze.json')
                report['passed']=True;entry.write(c,report)
                with patch.object(entry,'snapshot',return_value={'src/a':'changed'}):
                    with self.assertRaisesRegex(ValueError,'changed after preflight'):entry.freeze(p,m,c,t/'freeze.json')

    def test_episode_runner_uses_synthetic_inputs_and_preserves_stage_scope(self):
        import csv
        from test_pv_priority import readings
        from household_meter import tariff_bands
        from pv_priority_controller import VARIANTS
        with tempfile.TemporaryDirectory() as name:
            t=Path(name);(t/'experiments/household-v3').mkdir(parents=True)
            entry.write(t/'experiments/household-v3/cases.json',[dict(case_id='SYNTHETIC',customer=0,test_start='synthetic')])
            rows=[]
            for variant in VARIANTS:
                rows.append(dict(row_id='toy__'+variant,case_id='SYNTHETIC',tariff='signed',variant=variant,
                    terminal_value='0',states='11',capacity_kwh='15',charge_kw='5',discharge_kw='5',
                    eta_charge='.95',eta_discharge='.95',forecast='weekday',initial_soc_kwh='0',
                    episode_budget_cu='1' if variant.startswith('SCR') else '0'))
            matrix=t/'matrix.csv'
            with matrix.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            freeze=t/'freeze.json';freeze.write_text('{}')
            with patch.object(entry,'ROOT',t),\
                 patch.object(entry,'check_freeze',return_value={'matrix_path':str(matrix)}),\
                 patch('ausgrid_interval_loader.load_case',return_value=(readings(2),{'scope':'generated synthetic inputs'})),\
                 patch('household_meter.tariff_bands',side_effect=lambda days,kind:tariff_bands(2,kind)):
                entry.execute(freeze,t/'output')
            done=entry.read(t/'output/execution-completion.json')
            self.assertTrue(done['all_cases_complete'])
            self.assertFalse(done['probes_runtime_analysis_complete'])
            saved=entry.read(t/'output/cases/SYNTHETIC/results.json')
            self.assertEqual(len(saved['rows']),7)
            self.assertTrue(all(r['audit']['segments_checked']>0 for r in saved['rows']))
            self.assertTrue(all('unexecuted_discharge_request_kwh' in r['mechanism'] for r in saved['rows']))


if __name__=='__main__':unittest.main()
