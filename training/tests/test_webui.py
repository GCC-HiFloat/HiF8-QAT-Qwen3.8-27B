import pytest
from hif8_training import webui
from hif8_training.launch import parser


def test_formal_ui_preserves_epochs_and_recipe_dataset_list(tmp_path):
    steps, config, precision, train, val = webui.profile_defaults("sft")
    argv = webui.launch_arguments(precision, "sft", steps, "", train, val, "", config, tmp_path / "run")
    args = parser().parse_args(argv)
    assert args.max_steps is None
    assert args.train_data is None and args.val_data is None
    assert args.precision == "hif8_qat" and args.profile == "sft"
    assert args.config.endswith("qwen38_27b_sft.json")


@pytest.mark.parametrize("steps", [-1, 1.5, None])
def test_invalid_step_budget_is_not_silently_coerced(steps, tmp_path):
    with pytest.raises(ValueError):
        webui.launch_arguments("bf16", "sft", steps, "", "", "", "", "recipe.json", tmp_path)


def test_nested_runs_are_visible_and_external_runs_rejected(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    run = runs / "long-pilot/bf16-16384"
    run.mkdir(parents=True)
    (run / "recipe.json").write_text("{}")
    source = runs / "long-pilot/source"
    source.mkdir()
    (source / "recipe.json").write_text("{}")
    monkeypatch.setattr(webui, "RUNS", runs)
    assert webui.list_runs() == [str(run)]
    assert "正在初始化" in webui.inspect_run(str(run))[0]
    with pytest.raises(ValueError):
        webui.inspect_run(str(tmp_path))
