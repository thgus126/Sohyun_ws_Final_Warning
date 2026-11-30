#!/usr/bin/env python3
"""Publish one self-contained E0--E4 evidence-format review page."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any

from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _catalog(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("review expects exactly one event catalog row")
    return rows[0]


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _fmt_bytes(value: int) -> str:
    if value < 1024:
        return f"{value:,} B"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KiB"
    return f"{value / (1024 * 1024):.2f} MiB"


def _version(catalog: dict[str, Any], evidence_id: str) -> dict[str, Any]:
    rows = [row for row in catalog["evidence_versions"] if row["evidence_id"] == evidence_id]
    if not rows:
        raise ValueError(f"missing {evidence_id}")
    return max(rows, key=lambda row: int(row["version"]))


def _object_rows(e0: dict[str, Any]) -> str:
    rows = []
    for item in e0.get("objects", e0.get("priority_objects", [])):
        rows.append(
            "<tr>"
            f"<td><b>#{int(item['rank'])}</b></td>"
            f"<td><span class='class-pill'>{html.escape(str(item['class']))}</span></td>"
            f"<td>{html.escape(str(item.get('behavior_state', 'UNKNOWN')))}</td>"
            f"<td>{html.escape(str(item.get('reason', 'TRACKING_UNCERTAIN')))}</td>"
            "</tr>"
        )
    return "".join(rows) or "<tr><td colspan='4'>표시할 추적 객체 없음</td></tr>"


def build(args: argparse.Namespace) -> Path:
    comm = Path(args.communication_bundle).resolve(strict=True)
    source = Path(args.source_evidence_bundle).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"no-clobber output exists: {output}")
    output.mkdir(parents=True, exist_ok=False)

    catalog_path = comm / "evidence_catalog.jsonl"
    actions_path = comm / "contracts/action_mapping.json"
    models_path = comm / "models/model_registry.json"
    e0_path = source / "payloads/E0/alarm_core.compact.json"
    e1_path = source / "display/e1_driver_topdown.png"
    e2_path = comm / "payloads/E2/v1/current.jpg"
    e3_path = comm / "payloads/E3/v1/standalone_clip.mp4"
    e4_path = source / "stream/E4/e4_review.mp4"
    inputs = [catalog_path, actions_path, models_path, e0_path, e1_path, e2_path, e3_path, e4_path]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)

    catalog = _catalog(catalog_path)
    actions = _load_json(actions_path)
    models = _load_json(models_path)
    e0 = _load_json(e0_path)
    versions = {evidence_id: _version(catalog, evidence_id) for evidence_id in ("E0", "E1", "E2", "E3", "E4")}
    trigger = float(catalog["time"]["trigger_time_ms"])
    deadline = float(catalog["time"]["verification_deadline_time_ms"])

    e1_uri = _data_uri(e1_path, "image/png")
    e2_uri = _data_uri(e2_path, "image/jpeg")
    e3_uri = _data_uri(e3_path, "video/mp4")
    e4_uri = _data_uri(e4_path, "video/mp4")
    e0_json = html.escape(json.dumps(e0, ensure_ascii=False, indent=2))
    actions_json = html.escape(json.dumps(actions, ensure_ascii=False, indent=2))

    cards = []
    definitions = {
        "E0": ("경보 + 핵심정보", "MANDATORY", "항상 가장 먼저 전송"),
        "E1": ("LiDAR-only DRIVER BEV", "FALLBACK", "카메라 열화 또는 PPO 선택 불가 시 사용"),
        "E2": ("현재 사진", "PPO", "현재 상황을 한 장의 JPEG로 확인"),
        "E3": ("독립 2초 클립", "PPO", "E2 없이 단독 재생 가능한 H.264"),
        "E4": ("Best-effort 영상", "STREAM", "남는 대역폭에서만 전송하고 stall 평가"),
    }
    for evidence_id in ("E0", "E1", "E2", "E3", "E4"):
        row = versions[evidence_id]
        title, role, description = definitions[evidence_id]
        ready = float(row["ready_time_ms"])
        deadline_class = "ok" if ready <= deadline else "late"
        deadline_text = "마감 전 준비" if ready <= deadline else "마감 후 준비"
        cards.append(f"""
        <button class="summary-card" data-target="{evidence_id}" type="button">
          <span class="evidence-id">{evidence_id}</span>
          <span class="summary-main"><b>{title}</b><small>{role} · {_fmt_bytes(int(row['actual_bytes']))}</small></span>
          <span class="timing {deadline_class}">{deadline_text}<br>{ready:.1f} ms</span>
        </button>""")

    policy_actions = " · ".join(
        f"{row['action_index']}:{html.escape(row['action_id'])}" for row in actions["ppo_actions"]
    )
    compact_summary = e0.get("summary", {})
    page = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>E0–E4 evidence interface review</title>
<style>
:root{{--bg:#07101d;--panel:#111d2c;--line:#2a3b50;--text:#edf4fb;--muted:#9fb0c3;--cyan:#39d0ff;--green:#42dc8b;--amber:#ffc857;--red:#ff6b7a;--violet:#b899ff}}
*{{box-sizing:border-box}} body{{margin:0;background:linear-gradient(145deg,#07101d,#0b1625 55%,#0a1320);color:var(--text);font-family:Inter,Pretendard,"Noto Sans KR",system-ui,sans-serif}}
.wrap{{max-width:1500px;margin:auto;padding:26px}} h1{{margin:0 0 6px;font-size:30px}} h2{{font-size:21px;margin:0 0 12px}} p{{line-height:1.55}} .muted{{color:var(--muted)}}
.banner{{border:1px solid #34506b;background:#0d2031;border-radius:16px;padding:16px 19px;margin:18px 0;display:flex;gap:22px;align-items:center;justify-content:space-between}}
.badge{{display:inline-block;padding:5px 9px;border-radius:999px;background:#18344c;color:#8ee7ff;font-size:12px;font-weight:800;letter-spacing:.04em}}
.flow{{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-weight:800}} .arrow{{color:#668096}} .flow span{{padding:8px 11px;border:1px solid var(--line);border-radius:9px;background:#142334}}
.summary-grid{{display:grid;grid-template-columns:repeat(5,minmax(190px,1fr));gap:10px;margin:18px 0}}
.summary-card{{text-align:left;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:13px;cursor:pointer;display:grid;grid-template-columns:42px 1fr;gap:7px;min-height:112px}} .summary-card:hover{{border-color:var(--cyan);transform:translateY(-1px)}}
.evidence-id{{grid-row:1/3;font-size:21px;font-weight:900;color:var(--cyan)}} .summary-main small{{display:block;color:var(--muted);margin-top:5px}} .timing{{grid-column:2;font-size:12px}} .timing.ok{{color:var(--green)}} .timing.late{{color:var(--red)}}
.toolbar{{display:flex;gap:8px;flex-wrap:wrap;margin:18px 0}} .toolbar button{{border:1px solid var(--line);background:#102032;color:var(--text);padding:9px 14px;border-radius:10px;cursor:pointer;font-weight:700}} .toolbar button.active{{background:#1a455b;border-color:var(--cyan)}}
.evidence-section{{display:none;border:1px solid var(--line);background:rgba(17,29,44,.95);border-radius:18px;padding:20px;margin:14px 0}} .evidence-section.active{{display:block}}
.section-head{{display:flex;align-items:flex-start;justify-content:space-between;gap:15px;margin-bottom:15px}} .section-head p{{margin:5px 0;color:var(--muted)}}
.media-grid{{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(300px,.7fr);gap:18px}} .media-box{{background:#050a10;border:1px solid #26384a;border-radius:14px;padding:10px;min-height:220px;display:flex;align-items:center;justify-content:center}} img,video{{display:block;max-width:100%;max-height:700px;border-radius:8px}} video{{width:100%}}
.meta{{background:#0b1521;border:1px solid #25364a;border-radius:14px;padding:15px}} .meta dl{{display:grid;grid-template-columns:130px 1fr;gap:8px;margin:0}} dt{{color:var(--muted)}} dd{{margin:0;overflow-wrap:anywhere}} .warning{{color:var(--amber);font-weight:700}}
.alarm{{border-left:6px solid var(--amber);background:#251f11;padding:18px;border-radius:12px}} .alarm-state{{font-size:25px;font-weight:900;color:var(--amber)}} table{{width:100%;border-collapse:collapse;margin-top:13px}} th,td{{border-bottom:1px solid #314052;padding:10px 8px;text-align:left;font-size:14px}} th{{color:var(--muted)}} .class-pill{{font-weight:900;color:#fff;background:#285b74;padding:4px 8px;border-radius:7px}}
details{{margin-top:13px}} summary{{cursor:pointer;color:#8ee7ff}} pre{{white-space:pre-wrap;overflow-wrap:anywhere;color:#c9d8e8;background:#070e17;border-radius:10px;padding:13px;font-size:12px;max-height:460px;overflow:auto}}
.status-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:14px 0}} .status-card{{border:1px solid var(--line);border-radius:12px;padding:12px;background:#0c1825}} .status-card b{{display:block;color:var(--cyan);margin-bottom:5px}}
@media(max-width:1050px){{.summary-grid{{grid-template-columns:repeat(2,1fr)}}.media-grid{{grid-template-columns:1fr}}.status-grid{{grid-template-columns:repeat(2,1fr)}}}} @media(max-width:600px){{.wrap{{padding:14px}}.summary-grid,.status-grid{{grid-template-columns:1fr}}.banner{{display:block}}}}
</style></head><body><main class="wrap">
<span class="badge">evidence_interface.v1 · SINGLE-PAGE REVIEW</span>
<h1>E0–E4 통합 Evidence 형식</h1>
<p class="muted">사건 <b>{html.escape(str(catalog['identity']['event_id']))}</b>의 실제 생성 파일을 한 화면에 내장했습니다. 버튼을 눌러 개별 evidence를 확인하거나 전체 보기를 선택하세요.</p>
<div class="banner"><div><b>전송 정책</b><div class="flow"><span>E0 필수</span><i class="arrow">→</i><span>E1 fallback</span><i class="arrow">→</i><span>PPO E2/E3</span><i class="arrow">→</i><span>E4 best effort</span></div></div><div class="muted">trigger {trigger:.0f} ms<br>verification deadline {deadline:.0f} ms</div></div>
<div class="summary-grid">{''.join(cards)}</div>
<div class="toolbar"><button data-filter="ALL" class="active">전체 보기</button>{''.join(f'<button data-filter="{x}">{x}</button>' for x in ('E0','E1','E2','E3','E4'))}</div>

<section id="E0" class="evidence-section active"><div class="section-head"><div><h2>E0 — 경보 + 핵심정보</h2><p>gzip compact JSON · 항상 최우선 전송 · {_fmt_bytes(int(versions['E0']['actual_bytes']))}</p></div><span class="badge">MANDATORY</span></div>
<div class="alarm"><div class="alarm-state">{html.escape(str(e0['alert']['state']))}</div><p>이유: {html.escape(str(e0['alert']['reason']))}</p><p>Camera: <b>{html.escape(str(e0['sensor_status']['camera']))}</b> · LiDAR: <b>{html.escape(str(e0['sensor_status']['lidar']))}</b></p><p>추적 객체 {compact_summary.get('tracked_object_count',0)}개 · 상태 분포 {html.escape(str(compact_summary.get('behavior_state_counts',{})))}</p></div>
<table><thead><tr><th>순위</th><th>종류</th><th>행동 상태</th><th>세부 원인</th></tr></thead><tbody>{_object_rows(e0)}</tbody></table>
<details><summary>Compact E0 원문 보기</summary><pre>{e0_json}</pre></details></section>

<section id="E1" class="evidence-section active"><div class="section-head"><div><h2>E1 — 횡단 행동 중심 LiDAR DRIVER BEV</h2><p>E0와 동일한 behavior_state/reason을 LiDAR footprint 위에 시각화 · {_fmt_bytes(int(versions['E1']['actual_bytes']))}</p></div><span class="badge">FIXED FALLBACK</span></div>
<div class="media-grid"><div class="media-box"><img src="{e1_uri}" alt="E1 LiDAR DRIVER BEV"></div><aside class="meta"><dl><dt>전송 파일</dt><dd>roi_pillars.e1pb.zst</dd><dt>Ready</dt><dd>{versions['E1']['ready_time_ms']:.1f} ms</dd><dt>선택</dt><dd>PPO 외부 고정 fallback</dd><dt>Refresh</dt><dd>E1@1, E1@2 … versioned arrival</dd><dt>현재 상태</dt><dd class="warning">{html.escape(str(versions['E1']['status']))}</dd></dl><p class="warning">현재 화면은 형식 검토용입니다. 기존 E1 geometry가 diagnostic-only이므로 runtime 승인본은 아닙니다.</p></aside></div></section>

<section id="E2" class="evidence-section active"><div class="section-head"><div><h2>E2 — 현재 사진</h2><p>640 px JPEG · 깨끗한 카메라에서 즉시 현장 확인 · {_fmt_bytes(int(versions['E2']['actual_bytes']))}</p></div><span class="badge">MASKED PPO</span></div>
<div class="media-grid"><div class="media-box"><img src="{e2_uri}" alt="E2 current camera image"></div><aside class="meta"><dl><dt>Codec</dt><dd>JPEG Q60</dd><dt>Ready</dt><dd>{versions['E2']['ready_time_ms']:.1f} ms</dd><dt>Dependency</dt><dd>없음</dd><dt>Action</dt><dd>A1_E2 또는 A3_E2_E3</dd></dl></aside></div></section>

<section id="E3" class="evidence-section active"><div class="section-head"><div><h2>E3 — 독립 2초 클립</h2><p>standalone H.264 MP4 · E2 없이 단독 재생 · {_fmt_bytes(int(versions['E3']['actual_bytes']))}</p></div><span class="badge">MASKED PPO</span></div>
<div class="media-grid"><div class="media-box"><video src="{e3_uri}" controls muted playsinline preload="metadata"></video></div><aside class="meta"><dl><dt>Codec</dt><dd>H.264 MP4 standalone</dd><dt>Ready</dt><dd class="warning">{versions['E3']['ready_time_ms']:.1f} ms</dd><dt>E2 dependency</dt><dd>없음</dd><dt>Action</dt><dd>A2_E3 또는 A3_E2_E3</dd></dl><p class="warning">이 샘플에서는 현재 측정 생성시간 때문에 verification deadline 이후 준비됩니다.</p></aside></div></section>

<section id="E4" class="evidence-section active"><div class="section-head"><div><h2>E4 — Best-effort 영상</h2><p>HLS segment stream의 review 재생 · 총 {_fmt_bytes(int(versions['E4']['actual_bytes']))}</p></div><span class="badge">STREAM OUTSIDE PPO</span></div>
<div class="media-grid"><div class="media-box"><video src="{e4_uri}" controls muted loop playsinline preload="metadata"></video></div><aside class="meta"><dl><dt>전송 구조</dt><dd>m3u8 + TS segments</dd><dt>선택</dt><dd>PPO 대상 아님</dd><dt>우선순위</dt><dd>E0/E1/E2/E3 이후</dd><dt>평가</dt><dd>stall · 지연 · 최신성</dd></dl><p>이 영상은 HLS 내용을 확인하기 위한 MP4 review이며 실제 live controller 결과가 아닙니다.</p></aside></div></section>

<section class="evidence-section active"><h2>정책·모델 상태</h2><div class="status-grid"><div class="status-card"><b>PPO action</b>{html.escape(policy_actions)}</div><div class="status-card"><b>LightGBM</b>{html.escape(str(models['lightgbm']['status']))}</div><div class="status-card"><b>Masked PPO</b>{html.escape(str(models['masked_ppo']['status']))}</div><div class="status-card"><b>Production eligible</b>{str(bool(models['production_models_attached'])).upper()}</div></div><details><summary>Action mapping 원문</summary><pre>{actions_json}</pre></details></section>

<p class="muted">Research review only. 기존 zone·geometry 진단은 내부 metadata에 보존되며, 행동 상태는 운영 철도안전 승인 결과가 아닙니다. · <a href="review_manifest.json" style="color:#8ee7ff">review manifest</a></p>
</main><script>
const sections=[...document.querySelectorAll('.evidence-section[id]')];
function show(filter){{sections.forEach(s=>s.classList.toggle('active',filter==='ALL'||s.id===filter));document.querySelectorAll('.toolbar button').forEach(b=>b.classList.toggle('active',b.dataset.filter===filter));if(filter!=='ALL')document.getElementById(filter).scrollIntoView({{behavior:'smooth',block:'start'}});}}
document.querySelectorAll('.toolbar button').forEach(b=>b.addEventListener('click',()=>show(b.dataset.filter)));
document.querySelectorAll('.summary-card').forEach(b=>b.addEventListener('click',()=>show(b.dataset.target)));
</script></body></html>"""

    index_path = output / "index.html"
    exclusive_write_bytes(index_path, page.encode("utf-8"))
    manifest = {
        "schema": "e0_e4_single_page_review.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "event_id": catalog["identity"]["event_id"],
        "self_contained_media": True,
        "index": {"path": "index.html", "byte_size": index_path.stat().st_size, "sha256": sha256_file(index_path)},
        "source_files": [
            {"path": str(path), "byte_size": path.stat().st_size, "sha256": sha256_file(path)}
            for path in inputs
        ],
        "policy": "E0 mandatory -> E1 fixed fallback -> PPO E2/E3 -> E4 best effort",
        "models_attached": bool(models["production_models_attached"]),
        "claim_boundary": "Human-readable format review only; no operational safety or LTE-R SLA claim.",
    }
    exclusive_write_json(output / "review_manifest.json", manifest)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--communication-bundle", required=True)
    parser.add_argument("--source-evidence-bundle", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = build(args)
    print(json.dumps({"output": str(output), "index": str(output / 'index.html')}, indent=2))


if __name__ == "__main__":
    main()
