import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hands_control.config import Settings, load_settings
from hands_control.gestures import Action
from hands_control.mouse import DryRunMouse, make_mouse
from hands_control.cli import build_parser, main


class ConfigTests(unittest.TestCase):
    def test_defaults_validate(self):
        s = Settings().validate()
        self.assertEqual(s.mode, "relative")
        self.assertEqual(s.capture_width, 640)
        self.assertTrue(s.mirror)

    def test_json_roundtrip_and_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cfg.json"
            p.write_text(json.dumps({"sensitivity": 2.5, "preview": False, "mode": "absolute"}), encoding="utf-8")
            s = load_settings(str(p), {"sensitivity": 3.0, "dry_run": None})
            self.assertEqual(s.sensitivity, 3.0)
            self.assertFalse(s.preview)
            self.assertEqual(s.mode, "absolute")

    def test_unknown_key_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cfg.json"
            p.write_text(json.dumps({"no_such_option": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_settings(str(p))

    def test_invalid_values_raise(self):
        with self.assertRaises(ValueError):
            Settings(backend="v4l2").validate()
        with self.assertRaises(ValueError):
            Settings(mode="telepathy").validate()
        with self.assertRaises(ValueError):
            Settings(pinch_on=0.6, pinch_off=0.4).validate()
        with self.assertRaises(ValueError):
            Settings(fourcc="H264").validate()

    def test_winrt_backend_is_accepted(self):
        self.assertEqual(Settings(backend="winrt").validate().backend, "winrt")

    def test_preview_always_on_top_defaults_false_and_cli_flag(self):
        self.assertFalse(Settings().validate().preview_always_on_top)
        self.assertTrue(Settings(preview_always_on_top=True).validate().preview_always_on_top)
        a = build_parser().parse_args(["--preview-on-top"])
        self.assertTrue(a.preview_on_top)
        self.assertEqual(main(["--preview-on-top", "--print-config"]), 0)

    def test_clamping(self):
        s = Settings(capture_width=10, capture_height=99999, press_frames=0).validate()
        self.assertGreaterEqual(s.capture_width, 160)
        self.assertLessEqual(s.capture_height, 2160)
        self.assertEqual(s.press_frames, 1)

    def test_example_config_is_valid(self):
        example = ROOT / "config.example.json"
        if example.exists():
            s = load_settings(str(example))
            self.assertEqual(s.model_path, "models/hand_landmarker.task")


class MouseTests(unittest.TestCase):
    def test_dry_run_apply_and_release(self):
        m = DryRunMouse()
        m.apply([Action("move", dx=1.5, dy=-2.0), Action("left_down"), Action("scroll", value=120), Action("right_click")])
        self.assertEqual([e[0] for e in m.events], ["move", "left_down", "scroll", "right_click"])
        m.release_all()
        self.assertEqual(m.events[-1][0], "left_up")
        m.release_all()  # idempotent: not pressed any more
        self.assertEqual(len(m.events), 5)

    def test_make_mouse_dry_run(self):
        self.assertIsInstance(make_mouse(True), DryRunMouse)


class CliTests(unittest.TestCase):
    def test_parser_defaults(self):
        a = build_parser().parse_args([])
        self.assertIsNone(a.dry_run)
        self.assertIsNone(a.mode)

    def test_print_config(self):
        self.assertEqual(main(["--dry-run", "--print-config"]), 0)
        self.assertEqual(main(["--mode", "absolute", "--print-config"]), 0)

    def test_bad_values_return_2(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text("{not json", encoding="utf-8")
            self.assertEqual(main(["--config", str(p)]), 2)
            p.write_text(json.dumps({"backend": "wrong"}), encoding="utf-8")
            self.assertEqual(main(["--config", str(p)]), 2)


class WinRTStagingTests(unittest.TestCase):
    def test_stage_helper_copies_outside_workspace_to_localappdata(self):
        from hands_control import winrt_camera

        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as local_dir:
            src = Path(src_dir) / "winrt_camera.exe"
            src.write_bytes(b"MZ-fake-helper-bytes")
            old = os.environ.get("LOCALAPPDATA")
            os.environ["LOCALAPPDATA"] = local_dir
            try:
                staged = winrt_camera._stage_helper(src)
                self.assertEqual(staged, Path(local_dir) / "hands_control" / "bin" / "winrt_camera.exe")
                self.assertEqual(staged.read_bytes(), b"MZ-fake-helper-bytes")
                # second call keeps the same destination
                self.assertEqual(winrt_camera._stage_helper(src), staged)
            finally:
                if old is None:
                    os.environ.pop("LOCALAPPDATA", None)
                else:
                    os.environ["LOCALAPPDATA"] = old
if __name__ == "__main__":
    unittest.main()
