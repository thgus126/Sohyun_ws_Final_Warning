from pathlib import Path


def test_geometry_compiler_never_embeds_an_auto_approve_default() -> None:
    source = Path("tools/compile_geometry_approval.py").read_text(encoding="utf-8")
    assert 'submission.get(name) != "APPROVE"' in source
    template = Path("outputs/geometry_review_v1/approval_submission_template.json")
    if template.exists():
        assert '"UNREVIEWED"' in template.read_text(encoding="utf-8")
