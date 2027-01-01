from vision import convert


def test_cache_key_names_the_opset():
    assert convert.cache_key("yolo26x-seg", 1024, "92b3de0065766a17", "8.4.41") == f"yolo26x-seg-1024-92b3de006576-u8.4.41-o{convert.OPSET}"


def test_older_exports_of_the_same_weights_go(tmp_path):
    sha = "92b3de0065766a17180d6219858717dc"
    key = convert.cache_key("seg", 1024, sha, "8.4.41")
    keep = [f"{key}.onnx", f"{key}.json", "seg-640-92b3de006576-u8.4.41.onnx", "seg-1024-aaaaaaaaaaaa-u8.4.41.onnx", "pose-1024-92b3de006576-u8.4.41.onnx"]
    gone = ["seg-1024-92b3de006576-u8.4.41.onnx", "seg-1024-92b3de006576-u8.4.41.json", "seg-1024-92b3de006576-u8.4.40-o20.onnx"]
    for name in keep + gone:
        (tmp_path / name).write_text("x")
    convert.drop_older_exports(tmp_path, "seg", 1024, sha, key)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(keep)
