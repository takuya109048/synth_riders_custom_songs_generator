"""ローカル音源や学習済みモデルに依存しない譜面生成の回帰テスト。"""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_choreography as audit
from build_synth import _suggest_audio_delay, build_data_container
from generate_dance_chart import _select_rail_accents
from hand_flow import HandFlow
from playability_repair import refine_hand_flow
from rebuild_charts import SongJob, preview_job


def note(kind, beat, x, **extra):
    return dict(type=kind, beat=beat, x=x, y=-1, **extra)


class HandFlowTests(unittest.TestCase):
    def test_both_requires_both_hands_and_release(self):
        ns = [note("right", 0, 3), note("left", 0, -4),
              note("both", 0.5, 3), note("left", 1, -4)]
        flow = HandFlow(ns, {}, 0.5, 21.5)
        self.assertEqual(flow.metrics()["both_transition_overspeed"], 2)
        self.assertEqual(flow.metrics()["both_transition_max_sq_s"], 28.0)

    def test_repair_preserves_time_finish_and_input(self):
        ns = [note("left", 0, -4), note("both", 0.5, 3, _ending_lock=True)]
        original = copy.deepcopy(ns)
        fixed, info = refine_hand_flow(ns, [], 120, "Normal", None)
        self.assertEqual(ns, original)
        self.assertEqual(fixed[-1], original[-1])
        self.assertEqual(fixed[0]["beat"], 0)
        self.assertEqual(info["before"]["both_transition_overspeed"], 1)
        self.assertEqual(info["after"]["both_transition_overspeed"], 0)

    def test_interpolated_speed_and_plot_resnap(self):
        # 制御点間は 8 sq/s だが、補間曲線では 9 sq/s を超える。
        ns = [note("right", 0, 1, rail=[[3, -1, 0.5], [1, -1, 1]]),
              note("right", 0.5, 3), note("both", 3, -1)]
        flow = HandFlow(ns, {1: 0}, 0.5, 9)
        self.assertEqual(flow.metrics()["rail_curve_overspeed"], 1)
        flow.refine(lambda h, b, x, y: (x, y))
        self.assertEqual(flow.metrics()["rail_curve_overspeed"], 0)
        self.assertEqual(audit._classify_rail_beat_plots(ns)[0], {1: 0})
        self.assertEqual(ns[0]["rail"][0][0], ns[1]["x"])

    def test_rail_exit_uses_last_segment(self):
        ns = [note("left", 0, -3, rail=[[-4, -1, 1], [-2, -1, 1.5]]),
              note("left", 2, -4)]
        m = HandFlow(ns, {}, 0.5, 21.5).metrics()
        self.assertEqual(m["fast_rail_junction_reversals"], 1)

    def test_special_lock_in_either_direction(self):
        for a, b in [("right", "single"), ("both", "left"), ("single", "both")]:
            ns = [note(a, 0, 1, rail=[[2, -1, 1]]), note(b, 0.5, -2)]
            self.assertEqual(audit._special_conflicts(ns), 1)
        self.assertEqual(audit._special_conflicts([note("right", 0, 1), note("left", 0, -2)]), 0)


class MusicTests(unittest.TestCase):
    def test_preview_keeps_original_chart_and_analysis(self):
        source = SongJob(Path("charts/song.chart.json"), "song", "artist", Path("sources/song.mp3"),
                         None, Path("analysis/song.analysis.json"))
        folder = Path("previews/trial")
        preview = preview_job(source, folder, skip_analyze=False)
        self.assertEqual(preview.chart_path, folder / "song.chart.json")
        self.assertEqual(preview.synth_path, folder / "song.synth")
        self.assertEqual(preview.analysis_path, folder / "song.analysis.json")
        self.assertEqual(source.chart_path, Path("charts/song.chart.json"))
        self.assertEqual(preview_job(source, folder, skip_analyze=True).analysis_path, source.analysis_path)

    def test_only_small_consistent_mix_offsets_are_corrected(self):
        def suggest(segments, bias, passed=False):
            report = {"global_attack_bias_ms": bias,
                      "drift_segments": [{"median_signed_err_ms": value} for value in segments]}
            return _suggest_audio_delay({"passed": passed, "difficulties": {"Normal": report}})

        self.assertEqual(suggest([1, 2, -7, 19], 4), 6)
        self.assertEqual(suggest([-1, -2, 7, -19], -4), -6)
        self.assertEqual(suggest([-22, 0, 0, 22], 0), 0)
        self.assertEqual(suggest([40] * 4, 40), 0)
        self.assertEqual(suggest([20] * 2, 20), 0)
        self.assertEqual(suggest([3] * 4, 3, True), 0)

    def test_rail_accents_respect_attacks_rests_and_spacing(self):
        active = np.zeros(12, dtype=bool)
        active[[2, 3, 4, 6]] = True
        rest = np.zeros_like(active)
        rest[6] = True
        salience = np.ones(12)
        salience[[2, 4]] = 0.8
        selected = _select_rail_accents(0, 2.5, 0.5, 3, True, active, rest, salience, np.zeros_like(active))
        self.assertEqual(selected, [0.5, 1.0])

    def test_v20_rejects_off_grid_at_low_tempo(self):
        notes = [note("right", b, 2) for b in range(15)]
        notes[3]["beat"] += 0.125
        report = audit.audit_difficulty("Normal", {"notes": notes}, 100, 0, {
            "vocal_summary": {"mode": "vocal_musical_grid_v20"},
        })
        self.assertEqual(report["metrics"]["off_16th_grid_notes"], 1)
        self.assertTrue(any("16分グリッド" in msg for msg in report["failures"]))

    def test_build_rejects_silent_overwrite(self):
        with self.assertRaises(ValueError):
            build_data_container(120, {"notes": [note("left", 1, -2), note("left", 1, -3)]})
        with self.assertRaises(ValueError):
            build_data_container(120, {"walls": [{"type": "center", "beat": 1}] * 2})
        with self.assertRaises(ValueError):
            build_data_container(120, {"notes": [note("both", 1, 0, rail=[[20, 1, 2]])]})
