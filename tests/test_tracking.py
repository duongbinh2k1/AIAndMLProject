import hashlib

from tracking import data_hash, flatten


def test_flatten_nested_dict():
    assert flatten({"model": {"C": 2, "name": "logreg"}, "seed": 1}) == {
        "model.C": 2,
        "model.name": "logreg",
        "seed": 1,
    }


def test_data_hash_prefers_dvc_pointer(tmp_path):
    data = tmp_path / "d.csv"
    data.write_text("x\n")
    (tmp_path / "d.csv.dvc").write_text("outs:\n- md5: abc123\n  path: d.csv\n")
    assert data_hash(str(data)) == "abc123"


def test_data_hash_falls_back_to_file_md5(tmp_path):
    data = tmp_path / "d.csv"
    data.write_text("x\n")
    assert data_hash(str(data)) == hashlib.md5(b"x\n").hexdigest()
