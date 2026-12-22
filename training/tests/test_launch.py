import json

import pytest
from hif8_training.launch import parser, resolve_recipe, validate_dataset


def local_inputs(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    paths = []
    for split in ("train", "val"):
        path = tmp_path / f"{split}.jsonl"
        path.write_text(json.dumps({"messages": [{"role": "user", "content": split},
                                                 {"role": "assistant", "content": "answer"}]}) + "\n")
        paths.append(path)
    return model, paths


def test_all_devices_and_smoke_recipe(tmp_path):
    model, (train, val) = local_inputs(tmp_path)
    args = parser().parse_args(["--precision", "hif8_qat", "--profile", "smoke", "--model", str(model),
                               "--train-data", str(train), "--val-data", str(val)])
    recipe, _ = resolve_recipe(args)
    assert recipe["devices"] == ",".join(map(str, range(16)))
    assert recipe["swift"]["per_device_train_batch_size"] == 2
    assert recipe["swift"]["save_only_model"] is False
    assert recipe["swift"]["max_steps"] > recipe["observer_steps"]


def test_data_leakage_rejected(tmp_path):
    model, _ = local_inputs(tmp_path)
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"messages": [{"role": "user", "content": "hello"},
                                             {"role": "assistant", "content": "hi"}]}) + "\n")
    args = parser().parse_args(["--model", str(model), "--train-data", str(path), "--val-data", str(path)])
    with pytest.raises(ValueError, match="overlap"):
        resolve_recipe(args)


def test_no_assistant_target_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"messages": [{"role": "user", "content": "hello"}]}) + "\n")
    with pytest.raises(ValueError, match="target"):
        validate_dataset(path)


def audited_recipe(tmp_path):
    import hashlib

    from hif8_training.launch import ROOT
    model, paths = local_inputs(tmp_path)
    entries = []
    for path in paths:
        row = json.loads(path.read_text())
        row.update(provenance={"repo": "test"}, group_id=path.stem, length=20, supervised_tokens=4)
        path.write_text(json.dumps(row) + "\n")
        entries.append({"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"complete": True, "formal_training_ready": False, "files": entries}))
    recipe = json.loads((ROOT / "training/configs/qwen38_27b.json").read_text())
    recipe.update(precision="bf16", data_manifest=str(manifest))
    recipe["swift"].update(model=str(model), dataset=[str(paths[0])], val_dataset=[str(paths[1])],
                           max_steps=-1, num_train_epochs=1, enable_thinking=None)
    config = tmp_path / "recipe.json"
    config.write_text(json.dumps(recipe))
    return config, manifest, paths


def test_epoch_sft_requires_reviewed_and_available_data(tmp_path):
    config, manifest, paths = audited_recipe(tmp_path)
    args = parser().parse_args(["--config", str(config), "--profile", "sft"])
    with pytest.raises(ValueError, match="quality review"):
        resolve_recipe(args)
    spec = json.loads(manifest.read_text())
    spec["formal_training_ready"] = True
    manifest.write_text(json.dumps(spec))
    recipe, _ = resolve_recipe(args)
    assert recipe["swift"]["max_steps"] == -1
    assert recipe["swift"]["num_train_epochs"] == 1
    paths[0].unlink()
    with pytest.raises(FileNotFoundError):
        resolve_recipe(args)


def test_pilot_rejects_sequence_truncation(tmp_path):
    config, _, paths = audited_recipe(tmp_path)
    row = json.loads(paths[0].read_text())
    row["length"] = 20000
    paths[0].write_text(json.dumps(row) + "\n")
    args = parser().parse_args(["--config", str(config), "--profile", "pilot"])
    with pytest.raises(ValueError, match="length budget"):
        resolve_recipe(args)
