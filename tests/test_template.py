"""The conversion's template: the four Engram hash tables as they lie in dense.gguf, against the sha256 of the same bytes in the files ISTA-DASLab published."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ((5315200, 517120, "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"), (5832320, 384, "ed542f58c4b3593c4120e899620231785b695dfc61bcc3d04b61b113abd9cf9e"),
          (5832704, 384, "edf229962df441c86f9c20cbc126579dd548421e231250b146ee6f5bea0b2f8b"), (5833088, 64, "7345f44ec93e965df6581af59c78a5dd6efba7be2e855486450a6594d7ebd7c6"))


def test_the_conversion_has_its_template_and_downloads_nothing(tmp_path: Path) -> None:
    out = tmp_path / "template.gguf"
    subprocess.run([sys.executable, ROOT / "convert/template.py", out], check=True)
    with out.open("rb") as f:
        for offset, length, digest in TABLES:
            f.seek(offset)
            assert hashlib.sha256(f.read(length)).hexdigest() == digest
    for name in ("template.py", "dense.py"):
        assert "://" not in (ROOT / "convert" / name).read_text()
