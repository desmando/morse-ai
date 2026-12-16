import zipfile

from inference.fcc_uls import build_active_callsigns_index, is_us_pattern, load_active_callsigns


def test_is_us_pattern():
    for call in ("W1AW", "K5XYZ", "N0CALL", "AA1A", "AL7BC", "KD9QRS"):
        assert is_us_pattern(call)
    for dx in ("VE3ABC", "9A1A", "AM1ABC", "DL1XYZ", "JA1ABC"):
        assert not is_us_pattern(dx)


def test_build_and_load_index(tmp_path):
    zip_path = tmp_path / "l_amat.zip"
    index_path = tmp_path / "active_callsigns.txt"
    hd_content = "\n".join([
        "HD|1|2|3|W1AW|A|extra",
        "HD|1|2|3|K5OLD|E|expired",
        "HD|1|2|3|N0CANC|C|cancelled",
        "HD|1|2|3|aa1a|A|active",
        "short|line",
    ])
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("HD.dat", hd_content.encode("latin-1"))

    count = build_active_callsigns_index(zip_path=zip_path, index_path=index_path)
    assert count == 2
    loaded = load_active_callsigns(index_path=index_path)
    assert loaded == {"W1AW", "AA1A"}
    assert load_active_callsigns(index_path=tmp_path / "missing.txt") == set()
