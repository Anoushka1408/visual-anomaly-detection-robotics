from zipfile import ZipFile

import pytest

from scripts.restore_results import restore


def bundle(tmp_path, entries):
    archive = tmp_path / "evidence.zip"
    with ZipFile(archive, "w") as z:
        for name, value in entries:
            z.writestr(name, value)
    return archive


def test_restore_preserves_bytes_and_is_repeatable(tmp_path):
    archive = bundle(tmp_path, [("study/scores.csv", b"score\n1.5\n")])
    output = tmp_path / "output"
    assert restore(archive, output) == 1
    assert (output / "study/scores.csv").read_bytes() == b"score\n1.5\n"
    assert restore(archive, output) == 0


def test_modified_result_prevents_partial_restore(tmp_path):
    archive = bundle(tmp_path, [("first.csv", "new"), ("existing.csv", "old")])
    output = tmp_path / "output"
    output.mkdir()
    (output / "existing.csv").write_text("modified")
    with pytest.raises(ValueError, match="differs"):
        restore(archive, output)
    assert not (output / "first.csv").exists()
    assert (output / "existing.csv").read_text() == "modified"


@pytest.mark.parametrize(
    "name", ["../escape.csv", "/absolute.csv", "C:/escape.csv", "..\\escape.csv"]
)
def test_unsafe_member_is_rejected_before_writing(tmp_path, name):
    archive = bundle(tmp_path, [("safe.csv", "data"), (name, "bad")])
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Unsafe"):
        restore(archive, output)
    assert not output.exists()
