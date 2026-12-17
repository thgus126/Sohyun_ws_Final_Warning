"""Local launcher unit tests. Mocked subprocess tests are NOT ns-3 experiments."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_front_l_local_v4 as m


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="front_l_launcher_test_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.package = self.root / "package with spaces"
        self.bundle = self.package / "bundle"
        (self.bundle / "ns3").mkdir(parents=True)
        self.ns3 = self.root / "ns3 with spaces"
        (self.ns3 / "scratch").mkdir(parents=True)
        (self.ns3 / "ns3").touch()
        (self.ns3 / "ns3").chmod(0o755)
        (self.ns3 / "VERSION").write_text("3.47\n")
        (self.ns3 / "cmake-cache").mkdir()
        (self.ns3 / "cmake-cache/CMakeCache.txt").touch()
        (self.ns3 / f".lock-ns3_{sys.platform}_build").touch()
        for name in m.SOURCES:
            (self.bundle / "ns3" / name).write_text("fixture source " + name)
        m.write(self.package / "package_manifest.json", {"test_fixture": True})
        m.write(self.bundle / "bundle_manifest.json", {"test_fixture": True})
        self.cases = [{"case_id": "c1", "stage": "smoke"}, {"case_id": "c2", "stage": "smoke"},
                      {"case_id": "c3", "stage": "baseline_original"}]
        self.runner = Mock()
        self.runner.lines.return_value = self.cases
        self.args = argparse.Namespace(command="smoke", stage=None, max_runs=None, ns3_root=str(self.ns3),
                                       run_name="smoke_v1", jobs=2, dry_run=False, resume=False, configure=False)

    def audit(self):
        with patch.object(m.os, "geteuid", return_value=1000), patch.object(m.shutil, "which", return_value="/usr/bin/tool"):
            return m.preflight(self.ns3, self.bundle)

    def test_matching_configured_tree(self):
        audit = self.audit()
        self.assertEqual(audit["errors"], [])
        self.assertTrue(audit["configured"])
        self.assertEqual(set(audit["scratch_sources"].values()), {"WILL_INSTALL_NEW"})

    def test_wrong_root_and_version(self):
        (self.ns3 / "VERSION").write_text("3.40")
        self.assertTrue(any("3.47" in e for e in self.audit()["errors"]))
        with patch.object(m.os, "geteuid", return_value=1000):
            audit = m.preflight(self.package, self.bundle)
        self.assertTrue(any("--ns3-root" in e for e in audit["errors"]))

    def test_ancestor_discovery_and_explicit_paths(self):
        package = self.ns3 / "inputs/p"
        package.mkdir(parents=True)
        self.assertEqual(m.locate_ns3(None, package), self.ns3)
        self.assertEqual(m.locate_ns3(str(self.ns3), self.package), self.ns3)

    def test_source_install_idempotent_and_no_overwrite(self):
        m.install_sources(self.ns3, self.bundle)
        m.install_sources(self.ns3, self.bundle)
        target = self.ns3 / "scratch" / m.SOURCES[0]
        target.write_text("user work")
        with self.assertRaises(FileExistsError):
            m.install_sources(self.ns3, self.bundle)
        self.assertEqual(target.read_text(), "user work")
        self.assertTrue(any("no overwrite" in e for e in self.audit()["errors"]))

    def test_source_symlinks_rejected(self):
        (self.ns3 / "scratch" / m.SOURCES[0]).symlink_to(self.bundle / "ns3" / m.SOURCES[0])
        with self.assertRaises(ValueError):
            m.install_sources(self.ns3, self.bundle)

    def test_safe_run_names(self):
        for name in ("../source", "/tmp/x", "a/b", "", "x" * 65):
            with self.assertRaises(ValueError):
                m.run_directory(self.package, name)
        self.assertEqual(m.run_directory(self.package, "smoke_retry1"), self.package / "runs/smoke_retry1")

    def test_source_paths_cannot_escape_package(self):
        for path in ("../escape", "/tmp/escape"):
            with self.assertRaises(ValueError):
                m.contained(self.package, path)

    def test_run_requires_stage_no_accidental_all(self):
        with self.assertRaises(ValueError):
            m.select_cases(self.runner, self.bundle, "run", None, None)
        for stage in (["typo"],):
            with self.assertRaises(ValueError):
                m.select_cases(self.runner, self.bundle, "run", stage, None)
        for limit in (0, -1):
            with self.assertRaises(ValueError):
                m.select_cases(self.runner, self.bundle, "smoke", None, limit)
        chosen, stages = m.select_cases(self.runner, self.bundle, "smoke", None, None)
        self.assertEqual([c["case_id"] for c in chosen], ["c1", "c2"])
        self.assertEqual(stages, ["smoke"])

    def test_dry_run_no_writes_no_subprocess(self):
        self.args.dry_run = True
        self.runner.arguments.return_value = ["scratch/program", "--scheduleCsv=/space path/s.csv"]
        before = sorted(str(p) for p in self.root.rglob("*"))
        with patch.object(m, "execute") as execute, contextlib.redirect_stdout(io.StringIO()) as out:
            m.perform_run(self.package, self.bundle, self.runner, self.args)
        execute.assert_not_called()
        self.assertIn("DRY_RUN_NO_WRITES", out.getvalue())
        self.assertEqual(before, sorted(str(p) for p in self.root.rglob("*")))

    def test_verify_tampering_before_import(self):
        manifest = {"schema": m.PACKAGE_SCHEMA, "files": {"bundle/bundle_manifest.json": {"bytes": 1, "sha256": "bad"}}}
        (self.package / "package_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "integrity"):
            m.verify_package(self.package)

    def test_mocked_orchestration_build_and_smoke_then_analysis(self):
        audit = self.audit()
        with patch.object(m, "preflight", return_value=audit), patch.object(m, "execute") as execute, \
             patch.object(m, "completed_cases", side_effect=[[], ["c1", "c2"]]), \
             patch.object(m, "archive_run") as archive, contextlib.redirect_stdout(io.StringIO()):
            m.perform_run(self.package, self.bundle, self.runner, self.args)
        self.assertEqual(execute.call_count, 2)
        build = execute.call_args_list[0].args[0]
        self.assertEqual(build[1:], ["build", m.TARGET, "-j", "2"])
        argv = execute.call_args_list[1].args[0]
        self.assertIn(str(self.ns3), argv)
        self.assertIn(str(self.bundle), argv)
        self.assertEqual(argv[-2:], ["--stage", "smoke"])
        self.runner.analyze.assert_called_once()
        self.assertTrue(archive.call_args.args[-1].startswith("PASS_SELECTED_NS3"))

    def test_mocked_failure_keeps_logs_and_packs_without_analysis(self):
        with patch.object(m, "preflight", return_value=self.audit()), \
             patch.object(m, "completed_cases", return_value=[]), \
             patch.object(m, "execute", side_effect=RuntimeError("test compiler failure")), \
             patch.object(m, "archive_run") as archive:
            with self.assertRaisesRegex(RuntimeError, "compiler"):
                m.perform_run(self.package, self.bundle, self.runner, self.args)
        self.runner.analyze.assert_not_called()
        self.assertEqual(archive.call_args.args[-1], "FAILED_OR_INTERRUPTED")
        self.assertEqual(len(list(self.package.glob("runs/*/attempts/*/failure.json"))), 1)
        self.assertFalse(list(self.package.glob("runs/**/completion.json")))

    def test_partial_result_not_skipped(self):
        directory = self.package / "runs/smoke_v1"
        (directory / "results/c1").mkdir(parents=True)
        m.write(directory / "run_binding.json", {"bundle_manifest_sha256": m.sha256(self.bundle / "bundle_manifest.json"),
                "package_manifest_sha256": m.sha256(self.package / "package_manifest.json"), "ns3_root": str(self.ns3)})
        self.args.resume = True
        with patch.object(m, "preflight", return_value=self.audit()), patch.object(m, "completed_cases", return_value=[]), \
             patch.object(m, "execute") as execute, patch.object(m, "archive_run"):
            with self.assertRaisesRegex(FileExistsError, "Partial result"):
                m.perform_run(self.package, self.bundle, self.runner, self.args)
        execute.assert_not_called()
        self.assertTrue((directory / "results/c1").exists())

    def test_existing_run_requires_resume(self):
        (self.package / "runs/smoke_v1").mkdir(parents=True)
        with patch.object(m, "preflight", return_value=self.audit()):
            with self.assertRaisesRegex(FileExistsError, "--resume"):
                m.perform_run(self.package, self.bundle, self.runner, self.args)

    def test_result_archive_includes_logs_not_payloads(self):
        directory = self.package / "runs/unit_fixture"
        attempt = m.new_attempt(directory)
        m.write(attempt / "failure.json", {"test_fixture": True, "status": "FAILED"})
        with contextlib.redirect_stdout(io.StringIO()):
            archive = m.archive_run(self.package, directory, attempt, "TEST_FIXTURE_NOT_NS3")
        with tarfile.open(archive) as stream:
            names = stream.getnames()
        self.assertTrue(any(n.endswith("failure.json") for n in names))
        self.assertTrue(any(n.endswith("upload_manifest.json") for n in names))
        self.assertFalse(any("bundle" in n or "payload" in n for n in names))

    def test_real_process_error_log_is_preserved(self):
        # Runs Python, NOT a simulated/fake ns-3 executable.
        log = self.root / "process.log"
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Command failed"):
                m.execute([sys.executable, "-c", "print('fixture failure'); raise SystemExit(3)"], self.root, log)
        self.assertIn("fixture failure", log.read_text())

    def test_mock_configure_is_opt_in(self):
        audit = self.audit()
        audit["configured"] = False
        with patch.object(m, "preflight", return_value=audit), patch.object(m, "execute") as execute, patch.object(m, "archive_run"):
            with self.assertRaisesRegex(ValueError, "--configure"):
                m.perform_run(self.package, self.bundle, self.runner, self.args)
        execute.assert_not_called()

    def test_resume_binding_cannot_change_ns3_or_data(self):
        directory = self.package / "runs/smoke_v1"
        directory.mkdir(parents=True)
        m.write(directory / "run_binding.json", {"wrong_bundle": "x"})
        self.args.resume = True
        with patch.object(m, "preflight", return_value=self.audit()):
            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                m.perform_run(self.package, self.bundle, self.runner, self.args)


if __name__ == "__main__":
    unittest.main()
