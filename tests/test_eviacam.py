import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hands_control import eviacam
from hands_control.config import Settings


class EvicamProfileTests(unittest.TestCase):
    def test_profile_enables_tracking_and_writes_motion_settings(self):
        cfg = Settings(
            eviacam_x_speed=12, eviacam_y_speed=8, eviacam_acceleration=3,
            eviacam_smoothness=4, eviacam_dwell_s=0.8,
        ).validate()
        text = eviacam.build_profile_text(cfg)
        self.assertIn("[settings]", text)
        self.assertIn("currentProfile=default", text)
        self.assertIn("checkUpdatesAtStartup=0", text)
        self.assertIn("[settings/default]", text)
        # auto-enable tracking + skip the first-run wizard
        self.assertIn("enabledAtStartup=1", text)
        self.assertIn("runWizardAtStartup=0", text)
        self.assertIn("[settings/default/pointerAction]", text)
        self.assertIn("xSpeed=12", text)
        self.assertIn("ySpeed=8", text)
        self.assertIn("acceleration=3", text)
        self.assertIn("smoothness=4", text)
        self.assertIn("[settings/default/pointerAction/dwellclick]", text)
        self.assertIn("dwellTime=8", text)  # 0.8 s -> 8 deciseconds
        self.assertIn("beepOnClick=0", text)

    def test_dwell_time_is_clamped_to_eviacam_range(self):
        self.assertIn("dwellTime=2", eviacam.build_profile_text(Settings(eviacam_dwell_s=0.01).validate()))
        self.assertIn("dwellTime=50", eviacam.build_profile_text(Settings(eviacam_dwell_s=99.0).validate()))

    def test_write_profile_creates_ascii_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = eviacam.write_profile(Path(d) / "sub" / "profile.ini", Settings().validate())
            raw = p.read_bytes()
            raw.decode("ascii")
            self.assertIn(b"enabledAtStartup=1", raw)
            self.assertIn(b"\r\n", raw)

    def test_camera_env_overrides(self):
        base = {"PATH": "x", "EVIACAM_CAMERA_MODE": "1920x1080@60", "EVIACAM_CAMERA_BACKEND": "msmf", "KEEP": "1"}
        cfg = Settings(eviacam_camera_mode="640x480@30", eviacam_camera_backend="dshow", eviacam_adaptive=False).validate()
        env = eviacam.camera_env(cfg, base)
        self.assertEqual(env["EVIACAM_CAMERA_MODE"], "640x480@30")
        self.assertEqual(env["EVIACAM_CAMERA_BACKEND"], "dshow")
        self.assertEqual(env["EVIACAM_CAMERA_ADAPTIVE"], "off")
        self.assertEqual(env["KEEP"], "1")
        # auto mode removes inherited overrides so eViacam negotiates by itself
        cfg2 = Settings(eviacam_camera_mode="auto", eviacam_camera_backend="auto", eviacam_adaptive=True).validate()
        env2 = eviacam.camera_env(cfg2, base)
        self.assertNotIn("EVIACAM_CAMERA_MODE", env2)
        self.assertNotIn("EVIACAM_CAMERA_BACKEND", env2)
        self.assertEqual(env2["EVIACAM_CAMERA_ADAPTIVE"], "on")


class EvicamDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "repo"
        self.root.mkdir()
        self.env = {
            "LOCALAPPDATA": str(Path(self._tmp.name) / "local"),
            "ProgramFiles": str(Path(self._tmp.name) / "pf"),
            "ProgramFiles(x86)": str(Path(self._tmp.name) / "pf86"),
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _make(self, rel: str) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"MZ-fake")
        return p

    def test_missing_returns_none(self):
        self.assertIsNone(eviacam.find_eviacam_exe(self.root, "", self.env))

    def test_finds_bundled_eviacam_directory(self):
        self._make("eviacam/eViacam.exe")
        self.assertEqual(eviacam.find_eviacam_exe(self.root, "", self.env), (self.root / "eviacam" / "eViacam.exe").resolve())

    def test_finds_dist_extracted_release(self):
        p = self._make("dist/eViacam-r2/eViacam.exe")
        self.assertEqual(eviacam.find_eviacam_exe(self.root, "", self.env), p.resolve())

    def test_configured_relative_path_and_env_override_priority(self):
        custom = self._make("custom/eViacam.exe")
        self._make("eviacam/eViacam.exe")
        self.assertEqual(eviacam.find_eviacam_exe(self.root, "custom/eViacam.exe", self.env), custom.resolve())
        env_exe = Path(self._tmp.name) / "env" / "eViacam.exe"
        env_exe.parent.mkdir(parents=True)
        env_exe.write_bytes(b"MZ")
        env = dict(self.env, HANDS_CONTROL_EVIACAM=str(env_exe))
        self.assertEqual(eviacam.find_eviacam_exe(self.root, "custom/eViacam.exe", env), env_exe.resolve())

    def test_finds_installed_under_localappdata(self):
        p = Path(self.env["LOCALAPPDATA"]) / "Programs" / "eViacam" / "eViacam.exe"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"MZ")
        self.assertEqual(eviacam.find_eviacam_exe(self.root, "", self.env), p.resolve())

    def test_invalid_configured_path_falls_back_to_auto(self):
        p = self._make("eviacam/eViacam.exe")
        self.assertEqual(eviacam.find_eviacam_exe(self.root, "no/such/eViacam.exe", self.env), p.resolve())

    def test_finds_staged_cache_under_localappdata(self):
        local = Path(self.env["LOCALAPPDATA"])
        p = local / "hands_control" / "eviacam" / "eViacam.exe"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"MZ")
        self.assertEqual(eviacam.find_eviacam_exe(self.root, "", self.env), p.resolve())


class EvicamStagingTests(unittest.TestCase):
    """A runtime inside the Low-integrity DSH workspace must be staged out."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "repo"
        self.src_dir = self.root / "dist" / "eViacam"
        self.src_dir.mkdir(parents=True)
        self.src_exe = self.src_dir / "eViacam.exe"
        self.src_exe.write_bytes(b"MZ-old-runtime")
        (self.src_dir / "opencv_world4100.dll").write_bytes(b"dll-bytes")
        (self.src_dir / "zh_CN").mkdir()
        (self.src_dir / "zh_CN" / "eviacam.mo").write_bytes(b"mo")
        self.local = self.tmp / "local"
        self.env = {"LOCALAPPDATA": str(self.local)}
        self.expected = self.local / "hands_control" / "eviacam" / "eViacam.exe"

    def tearDown(self):
        self._tmp.cleanup()

    def test_workspace_runtime_is_copied_to_medium_location(self):
        staged = eviacam.stage_runtime(self.src_exe, root=self.root, env=self.env)
        self.assertEqual(staged, self.expected)
        self.assertEqual(staged.read_bytes(), b"MZ-old-runtime")
        self.assertEqual((staged.parent / "opencv_world4100.dll").read_bytes(), b"dll-bytes")
        self.assertTrue((staged.parent / "zh_CN" / "eviacam.mo").is_file())
        self.assertTrue((staged.parent / eviacam.STAGE_MARKER).is_file())

    def test_second_launch_reuses_cache_until_source_changes(self):
        staged = eviacam.stage_runtime(self.src_exe, root=self.root, env=self.env)
        with mock.patch.object(eviacam.shutil, "copytree", side_effect=AssertionError("cache should be reused")):
            again = eviacam.stage_runtime(self.src_exe, root=self.root, env=self.env)
        self.assertEqual(again, staged)
        self.src_exe.write_bytes(b"MZ-new-runtime-version")
        updated = eviacam.stage_runtime(self.src_exe, root=self.root, env=self.env)
        self.assertEqual(updated.read_bytes(), b"MZ-new-runtime-version")

    def test_already_staged_exe_is_returned_as_is(self):
        staged = eviacam.stage_runtime(self.src_exe, root=self.root, env=self.env)
        with mock.patch.object(eviacam.shutil, "copytree", side_effect=AssertionError("must not copy again")):
            same = eviacam.stage_runtime(staged, root=self.root, env=self.env)
        self.assertEqual(same, staged)

    def test_installed_runtime_outside_workspace_is_used_directly(self):
        installed = self.local / "Programs" / "eViacam" / "eViacam.exe"
        installed.parent.mkdir(parents=True)
        installed.write_bytes(b"MZ-installed")
        with mock.patch.object(eviacam.shutil, "copytree", side_effect=AssertionError("installed copy must not be staged")):
            result = eviacam.stage_runtime(installed, root=self.root, env=self.env)
        self.assertEqual(result, installed.resolve())

class EvicamProcessTests(unittest.TestCase):
    def test_validate_clamps_eviacam_fields(self):
        s = Settings(
            eviacam_x_speed=99, eviacam_y_speed=-3, eviacam_acceleration=9,
            eviacam_smoothness=99, eviacam_dwell_s=99.0, eviacam_camera_backend="dshow",
        ).validate()
        self.assertEqual((s.eviacam_x_speed, s.eviacam_y_speed), (30, 0))
        self.assertEqual((s.eviacam_acceleration, s.eviacam_smoothness), (5, 8))
        self.assertEqual(s.eviacam_dwell_s, 5.0)
        self.assertEqual(s.eviacam_camera_backend, "dshow")
        with self.assertRaises(ValueError):
            Settings(eviacam_camera_backend="v4l2").validate()

    def test_stop_process_terminates_child(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.assertIsNone(proc.poll())
            eviacam.stop_process(proc, timeout=3.0)
            self.assertIsNotNone(proc.poll())
        finally:
            if proc.poll() is None:
                proc.kill()

    def test_stop_process_accepts_already_exited_or_none(self):
        eviacam.stop_process(None)
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait(timeout=10)
        eviacam.stop_process(proc)
        self.assertIsNotNone(proc.poll())


if __name__ == "__main__":
    unittest.main()
