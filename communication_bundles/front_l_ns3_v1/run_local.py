#!/usr/bin/env python3
"""Relocatable, stdlib-only local entry point for the frozen front_l v3 bundle."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import uuid

TARGET = "scratch/lte_railway_front_l_refresh_v3"
SOURCES = ("lte_railway_front_l_refresh_v3.cc", "front_l_refresh_core_v3.h")
PACKAGE_SCHEMA = "front_l_local_ns3_package.v4"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def contained(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe relative path: {relative}")
    path = (root / rel).resolve(strict=True)
    if root.resolve() not in path.parents:
        raise ValueError(f"Path escapes package: {relative}")
    return path


def verify_package(package):
    if (package / ".incomplete").exists():
        raise ValueError("Incomplete local package")
    manifest = read(package / "package_manifest.json")
    if manifest.get("schema") != PACKAGE_SCHEMA:
        raise ValueError("Not a front_l local v4 package")
    for name, expected in manifest["files"].items():
        path = contained(package, name)
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Package integrity failure: {name}")
    bundle = contained(package, manifest["bundle_directory"])
    if sha256(bundle / "bundle_manifest.json") != manifest["bundle_manifest_sha256"]:
        raise ValueError("Frozen data manifest changed")
    # Import only after verifying the packaged source hashes; never import a cwd module.
    sys.dont_write_bytecode = True
    for name in ("run_multicamera_ns3_v1", "run_front_l_refresh_ns3_v3"):
        spec = importlib.util.spec_from_file_location(name, bundle / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    runner = sys.modules["run_front_l_refresh_ns3_v3"]
    validation = runner.verify(bundle)
    return bundle, runner, validation


def locate_ns3(explicit, package):
    if explicit:
        root = Path(explicit).expanduser().resolve()
        return root
    candidates = [*package.parents, Path.cwd(), Path.home() / "ns3/ns-allinone-3.47/ns-3.47"]
    for root in candidates:
        if (root / "ns3").is_file() and (root / "scratch").is_dir():
            return root.resolve()
    raise ValueError("ns-3를 찾지 못했습니다. --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 을 지정하세요.")


def preflight(root, bundle):
    errors, warnings = [], []
    if sys.version_info < (3, 10):
        errors.append("Python >= 3.10 required")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        errors.append("Run as a normal user, not sudo/root (ns-3 rejects root execution)")
    if not (root / "ns3").is_file() or not (root / "scratch").is_dir():
        errors.append("--ns3-root must contain ns3 and scratch/, not inputs/ or the bundle directory")
    if (root / "ns3").is_file() and not os.access(root / "ns3", os.X_OK):
        errors.append("ns3 wrapper is not executable; check your local ns-3 installation")
    version = (root / "VERSION").read_text().strip() if (root / "VERSION").is_file() else None
    if version and version != "3.47":
        errors.append(f"This package targets ns-3.47, found VERSION={version}")
    if not version:
        warnings.append("VERSION file absent; ns-3.47 version could not be confirmed")
    programs = {name: shutil.which(name) for name in ("cmake", "c++", "ninja", "make")}
    if not programs["cmake"] or not programs["c++"]:
        errors.append("CMake and a C++ compiler must already be installed")
    if not programs["ninja"] and not programs["make"]:
        errors.append("A CMake build backend (ninja or make) is required")
    source_state = {}
    for name in SOURCES:
        target = root / "scratch" / name
        if target.is_symlink():
            source_state[name] = "SYMLINK_REFUSED"
            errors.append(f"Refuse scratch source symlink: {target}")
        elif target.exists():
            same = target.is_file() and sha256(target) == sha256(bundle / "ns3" / name)
            source_state[name] = "MATCHING" if same else "CONFLICT"
            if not same:
                errors.append(f"Existing source differs, no overwrite: {target}")
        else:
            source_state[name] = "WILL_INSTALL_NEW"
    configured = (root / "cmake-cache/CMakeCache.txt").is_file() and (root / f".lock-ns3_{sys.platform}_build").is_file()
    if not configured:
        warnings.append("Not configured: use --configure on first smoke/run, or configure ns-3 yourself")
    return {"status": "BLOCKED" if errors else "PREFLIGHT_PASS", "ns3_root": str(root),
            "ns3_version": version, "python": sys.version, "platform": platform.platform(),
            "programs": programs, "configured": configured, "scratch_sources": source_state,
            "errors": errors, "warnings": warnings}


def select_cases(runner, bundle, command, stages, max_runs):
    cases = runner.lines(bundle / "experiment_matrix.jsonl")
    if command == "smoke":
        if stages:
            raise ValueError("smoke uses exactly the smoke stage; use run for other stages")
        stages = ["smoke"]
    if not stages:
        raise ValueError("run에는 --stage가 필요합니다. 먼저 smoke를 실행하세요.")
    unknown = set(stages) - {c["stage"] for c in cases}
    if unknown:
        raise ValueError(f"Unknown stages: {sorted(unknown)}")
    chosen = [c for c in cases if c["stage"] in stages]
    if max_runs is not None:
        if max_runs < 1:
            raise ValueError("--max-runs must be positive")
        chosen = chosen[:max_runs]
    return chosen, stages


def run_directory(package, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("--run-name: use 1–64 letters, digits, _ or - (no paths)")
    if (package / "runs").is_symlink() or (package / "runs" / name).is_symlink():
        raise ValueError("Symlink run directories are not supported")
    return package / "runs" / name


def install_sources(root, bundle):
    for name in SOURCES:
        source, target = bundle / "ns3" / name, root / "scratch" / name
        if target.is_symlink():
            raise ValueError(f"Source symlink refused: {target}")
        if target.exists():
            if sha256(target) != sha256(source):
                raise FileExistsError(f"Existing source retained, not overwritten: {target}")
        else:
            with source.open("rb") as inp, target.open("xb") as out:
                shutil.copyfileobj(inp, out)


def execute(argv, cwd, log):
    print("$ " + shlex.join(map(str, argv)), flush=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
    with log.open("x", encoding="utf-8") as stream:
        stream.write("$ " + shlex.join(map(str, argv)) + "\n")
        stream.flush()
        with subprocess.Popen(list(map(str, argv)), cwd=cwd, env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    stream.write(line)
                    stream.flush()
                code = proc.wait()
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
    if code:
        raise RuntimeError(f"Command failed ({code}); see {log}")


def completed_cases(runner, bundle, results):
    cases = {c["case_id"]: c for c in runner.lines(bundle / "experiment_matrix.jsonl")}
    catalog = runner.lines(bundle / "evidence_catalog.jsonl")
    done = []
    for receipt in sorted(results.glob("*/run_complete.json")):
        case = cases.get(receipt.parent.name)
        if case is None:
            raise ValueError(f"Unrecognized result directory: {receipt.parent}")
        runner.checked_receipt(receipt.parent, case, bundle)
        runner.validate_result(receipt.parent, case, runner.schedule_rows(catalog, case))
        done.append(case["case_id"])
    return done


def archive_run(package, directory, attempt, status):
    # Includes error logs and incomplete cases, never the sensor payloads or raw sources.
    paths = sorted(p for p in directory.rglob("*") if p.is_file())
    if any(p.is_symlink() for p in directory.rglob("*")):
        raise ValueError("Refusing symlink in result archive")
    files = {p.relative_to(directory).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in paths}
    receipt = attempt / "upload_manifest.json"
    write(receipt, {"schema": "front_l_local_upload.v1", "status": status,
                    "files": files, "note": "Only validated run_complete receipts count as ns-3 results; logs may describe failures"})
    output = package / f"results_{directory.name}_{attempt.name}.tar.gz"
    with output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for path in [*paths, receipt]:
            archive.add(path, arcname=f"{directory.name}/{path.relative_to(directory).as_posix()}", recursive=False)
    print(f"업로드할 결과/로그: {output}", flush=True)
    return output


def new_attempt(directory):
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    attempt = directory / "attempts" / name
    attempt.mkdir(parents=True)
    return attempt


def perform_run(package, bundle, runner, args):
    chosen, stages = select_cases(runner, bundle, args.command, args.stage, args.max_runs)
    root = locate_ns3(args.ns3_root, package)
    name = args.run_name or ("smoke_v1" if args.command == "smoke" else "experiment_v1")
    directory = run_directory(package, name)
    build = [str(root / "ns3"), "build", TARGET, "-j", str(args.jobs)]
    argv = [sys.executable, "-u", str(bundle / "run_front_l_refresh_ns3_v3.py"), "run",
            "--bundle", str(bundle), "--ns3-root", str(root), "--results-dir", str(directory / "results")]
    for stage in stages:
        argv += ["--stage", stage]
    if args.max_runs is not None:
        argv += ["--max-runs", str(args.max_runs)]
    if args.resume:
        argv.append("--resume")
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN_NO_WRITES_NO_NS3_EXECUTION", "cases": len(chosen),
                          "source_install": list(SOURCES), "build_argv": build, "runner_argv": argv}, indent=2))
        catalog = runner.lines(bundle / "evidence_catalog.jsonl")
        for case in chosen:
            out = directory / "results" / case["case_id"]
            print(shlex.join(runner.arguments(case, out / "schedule.csv", out, runner.schedule_rows(catalog, case))))
        return
    audit = preflight(root, bundle)
    if not audit["configured"] and not args.configure:
        audit["errors"].append("First configure ns-3, or add --configure to this command")
    if directory.exists() and not args.resume:
        raise FileExistsError(f"Run retained: {directory}; use --resume or a NEW --run-name")
    binding = {"bundle_manifest_sha256": sha256(bundle / "bundle_manifest.json"),
               "package_manifest_sha256": sha256(package / "package_manifest.json"), "ns3_root": str(root)}
    if directory.exists():
        if not (directory / "run_binding.json").is_file() or read(directory / "run_binding.json") != binding:
            raise ValueError("Resume binding mismatch; use a new --run-name")
    else:
        directory.mkdir(parents=True)
        write(directory / "run_binding.json", binding)
    attempt = new_attempt(directory)
    write(attempt / "environment.json", audit)
    write(attempt / "request.json", {"selected_cases": [c["case_id"] for c in chosen],
                                    "stages": stages, "argv": argv, "build_argv": build, "resume": args.resume})
    status = "FAILED_OR_INTERRUPTED"
    try:
        if audit["errors"]:
            raise ValueError("\n".join(audit["errors"]))
        # Check partial/conflicting results before modifying scratch or starting an expensive build.
        done = completed_cases(runner, bundle, directory / "results")
        for case in chosen:
            out = directory / "results" / case["case_id"]
            if out.exists() and (not args.resume or case["case_id"] not in done):
                raise FileExistsError(f"Partial result preserved: {out}; retry with a NEW --run-name")
        install_sources(root, bundle)
        if not audit["configured"]:
            execute([root / "ns3", "configure"], root, attempt / "configure.log")
        execute(build, root, attempt / "build.log")
        execute(argv, package, attempt / "runner.log")
        done = completed_cases(runner, bundle, directory / "results")
        if not {c["case_id"] for c in chosen}.issubset(done):
            raise ValueError("Runner returned without all selected validated ns-3 receipts")
        runner.analyze(bundle, directory / "results", attempt / "analysis")
        status = "PASS_SELECTED_NS3_CASES_EXECUTED_VALIDATED_AND_ANALYZED"
        write(attempt / "completion.json", {"status": status, "selected_cases": [c["case_id"] for c in chosen],
                                            "validated_cases_in_run": done,
                                            "claim": "Transport simulation only, no PPO, no real decoder/player or safety accuracy claim"})
        print(f"검증 완료: {len(chosen)} selected cases; 분석: {attempt / 'analysis'}", flush=True)
    except BaseException as exc:
        write(attempt / "failure.json", {"status": status, "error_type": type(exc).__name__, "error": str(exc)})
        raise
    finally:
        archive_run(package, directory, attempt, status)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "doctor", "list", "smoke", "run", "analyze", "pack"))
    parser.add_argument("--package", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--ns3-root", help="ns-3 root containing ns3 + scratch/, not bundle/inputs")
    parser.add_argument("--stage", action="append")
    parser.add_argument("--run-name", help="Separate output namespace; default smoke_v1 / experiment_v1")
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--jobs", type=int, default=2, help="Build parallelism, not concurrent simulations")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--configure", action="store_true", help="Configure only if no existing ns-3 configuration")
    parser.add_argument("--dry-run", action="store_true", help="Print selected commands, no install/build/run/write")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.dry_run and args.command not in ("smoke", "run"):
        parser.error("--dry-run is only for smoke/run")
    package = args.package.expanduser().resolve(strict=True)
    bundle, runner, valid = verify_package(package)
    if args.command == "verify":
        print(json.dumps(valid, indent=2))
    elif args.command == "list":
        print(json.dumps(dict(Counter(c["stage"] for c in runner.lines(bundle / "experiment_matrix.jsonl"))), indent=2))
    elif args.command == "doctor":
        audit = preflight(locate_ns3(args.ns3_root, package), bundle)
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return 2 if audit["errors"] else 0
    elif args.command in ("smoke", "run"):
        perform_run(package, bundle, runner, args)
    else:
        if not args.run_name:
            parser.error("analyze/pack requires --run-name")
        directory = run_directory(package, args.run_name)
        if not (directory / "run_binding.json").is_file():
            raise ValueError(f"No local run at {directory}")
        binding = read(directory / "run_binding.json")
        if binding["bundle_manifest_sha256"] != sha256(bundle / "bundle_manifest.json") or binding["package_manifest_sha256"] != sha256(package / "package_manifest.json"):
            raise ValueError("Result binding mismatch")
        done = completed_cases(runner, bundle, directory / "results")
        attempt = new_attempt(directory)
        if args.command == "analyze":
            runner.analyze(bundle, directory / "results", attempt / "analysis")
        write(attempt / "collection.json", {"command": args.command, "validated_cases": done,
                                           "status": "COLLECTION_ONLY_NOT_NEW_SIMULATION"})
        archive_run(package, directory, attempt, "COLLECTION_ONLY_NOT_NEW_SIMULATION")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)
