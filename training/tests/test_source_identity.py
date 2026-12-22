"""Check source availability without a private source archive."""
import pytest
from hif8_training import source_identity


def test_selected_source_must_exist(tmp_path):
    path = tmp_path / "prepare.py"
    path.write_text("pass\n")
    source_identity.verify_source("prepare.py", root=tmp_path)
    path.write_text("VALUE = 1\n")
    source_identity.verify_source("prepare.py", root=tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        source_identity.verify_source("prepare.py", root=tmp_path)
