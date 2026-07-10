from pathlib import Path


def test_aiworker_never_imports_photogrammetry_pipeline():
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in root.rglob("*.py"):
        if path.parent.name == "tests":
            continue
        text = path.read_text(encoding="utf-8")
        if "import reconstruction_pipeline" in text:
            offenders.append(str(path.relative_to(root)))
    assert offenders == []
