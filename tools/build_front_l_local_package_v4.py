#!/usr/bin/env python3
"""Copy the immutable v3 bundle into a no-clobber portable local run package."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import tarfile

from run_front_l_local_v4 import PACKAGE_SCHEMA, sha256, verify_package, write
import run_front_l_refresh_ns3_v3 as runner


def inventory(root):
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("No symlinks allowed in the portable data source")
    return {p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(root.rglob("*")) if p.is_file()}


def build(source, output, launcher, readme):
    source = source.resolve(strict=True)
    output = output.resolve()
    archive_path = output.with_suffix(".tar.gz")
    if output.exists() or archive_path.exists():
        raise FileExistsError("Use a new output directory and archive name")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Package output must be separate from its frozen source")
    if (source / "results").exists() or (source / "runs").exists():
        raise ValueError("Source must be a frozen input bundle, not a local run directory")
    validation = runner.verify(source)
    before = inventory(source)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    shutil.copytree(source, output / "bundle")
    shutil.copyfile(launcher, output / "run_local.py")
    shutil.copyfile(readme, output / "README_LOCAL_KO.md")
    after_copy = inventory(output / "bundle")
    if after_copy != before or inventory(source) != before:
        raise ValueError("Frozen source/copy changed during packaging")
    html = '''<!doctype html><html lang="ko"><meta charset="utf-8"><title>front_l 로컬 ns-3 실행</title>
<style>body{font:18px/1.65 system-ui;max-width:1000px;margin:40px auto;padding:0 22px;background:#f5f7fb;color:#17243b}pre{background:#17243b;color:#fff;padding:20px;overflow:auto}a{color:#164eb0}section{background:#fff;padding:24px;margin:20px 0;border-radius:12px}</style>
<h1>front_l E0–E4 → 로컬 ns-3</h1><p>30 train 사건 · E4 1초 갱신 · 기본 freshness 2초</p>
<section><h2>1. 압축 파일을 로컬 PC로 다운로드</h2><p>ns3_front_l_local_v4.tar.gz를 로컬 ns-3의 inputs/ 아래 해제하세요. 이 페이지는 실행 상태를 가장하지 않으며 시뮬레이션은 로컬 터미널에서 실행합니다.</p></section>
<section><h2>2. 패키지 폴더에서 실행</h2><pre>python3 run_local.py verify
python3 run_local.py doctor
python3 run_local.py smoke</pre><p>상위 경로에서 ns-3를 자동 탐색합니다. 필요하면 --ns3-root를 지정하세요. 빌드 → E4 없음/있음 2회 → 결과 검증 → 분석 → 업로드 archive를 자동 수행합니다.</p><p><a href="README_LOCAL_KO.md">경로가 포함된 상세 명령·오류 해결·전체 실험 안내</a></p></section>
<section><h2>3. 결과 업로드</h2><p>results_smoke_v1_*.tar.gz 파일 하나를 서버로 가져오세요. 실패해도 환경정보와 로그를 보존합니다.</p></section>
<section><h2>고정된 데이터 보기</h2><p><a href="bundle/index.html">기존 E0–E4 통합 검토 화면 열기</a> · <a href="package_manifest.json">패키지 hash manifest</a></p><p>원본 v3 데이터와 perception은 수정하지 않았습니다. 이 패키지는 바이트·준비시간 기반 LTE DL baseline이며 PPO, 실제 영상 디코딩/재생 실험은 아닙니다. 서버에서 ns-3 전체 빌드/실행은 미실시입니다.</p></section></html>'''
    with (output / "index.html").open("x", encoding="utf-8") as stream:
        stream.write(html)
    files = inventory(output)
    del files[".incomplete"]
    write(output / "package_manifest.json", {"schema": PACKAGE_SCHEMA, "bundle_directory": "bundle",
          "bundle_manifest_sha256": sha256(source / "bundle_manifest.json"), "files": files,
          "source_validation": validation, "source_files_changed": 0,
          "ns3_execution_status": "NOT_EXECUTED_ON_SERVER", "target_version": "3.47"})
    # Only this builder's completion marker is removed; no source or previous output is modified.
    (output / ".incomplete").unlink()
    _, _, checked = verify_package(output)
    with archive_path.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        archive.add(output, arcname=output.name)
    if inventory(source) != before:
        raise ValueError("Frozen source changed after archive generation")
    result = {"status": "PASS_PACKAGE_NOT_NS3_EXECUTION", "output": str(output),
              "archive": str(archive_path), "archive_bytes": archive_path.stat().st_size,
              "archive_sha256": sha256(archive_path), "bundle": checked,
              "source_files_checked": len(before), "source_files_changed": 0}
    write(output.with_name(output.name + "_build_receipt.json"), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--launcher", type=Path, default=Path(__file__).with_name("run_front_l_local_v4.py"))
    p.add_argument("--readme", type=Path, default=Path(__file__).resolve().parents[1] / "ns3_integration/FRONT_L_LOCAL_NS3_V4_README.md")
    a = p.parse_args()
    print(json.dumps(build(a.source_bundle, a.output, a.launcher, a.readme), ensure_ascii=False, indent=2))
