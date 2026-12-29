from tracking import data_hash, flatten


def test_flatten():
    assert flatten({"model": {"C": 2}, "seed": 1}) == {"model.C": 2, "seed": 1}


def test_data_hash_reads_the_dvc_file(tmp_path):
    (tmp_path / "d.csv.dvc").write_text("outs:\n- md5: abc123\n  path: d.csv\n")
    assert data_hash(str(tmp_path / "d.csv")) == "abc123"
