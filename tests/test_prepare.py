import importlib
import json
import sys
import types
from types import SimpleNamespace

from datasets import Dataset


def test_valid_pair_survives_invalid_duplicate(tmp_path, monkeypatch):
    # wandb and the tokenizer come from optional extras; stub them so prepare
    # can be imported under the lightweight `.[dev]` install too.
    wandb = types.ModuleType("wandb")
    wandb.login = lambda **kwargs: None
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    models = types.ModuleType("src.models")
    models.Tokenizer = lambda: SimpleNamespace(count_tokens=lambda messages: 1)
    monkeypatch.setitem(sys.modules, "src.models", models)
    prepare = importlib.import_module("src.prepare")

    # The first row is invalid (empty Arabic) but shares its English text with
    # a valid row. It must not claim the dedup key before the validity filter.
    ds = Dataset.from_dict(
        {
            "English": [
                "hello",
                "hello",
                "second",
                "third",
                "fourth",
                "fifth",
                "sixth",
            ],
            "Arabic": ["", "ازيك", "ثاني", "ثالث", "رابع", "خامس", "سادس"],
        }
    )
    monkeypatch.setattr(prepare.DataLoader, "data_load", lambda self: {"train": ds})
    monkeypatch.setattr(
        prepare,
        "get_settings",
        lambda: SimpleNamespace(
            DATA_NAME="x",
            TOKENIZER_MAX_LENGTH=1024,
            VAL_SIZE=0.5,
            TEST_SIZE=0.5,
            HF_TOKEN="x",
            WANDB_API_KEY="x",
        ),
    )
    monkeypatch.setattr(prepare, "login", lambda **kwargs: None)
    monkeypatch.chdir(tmp_path)

    prepare.main()

    rows = []
    for name in ("train.json", "val.json", "test_en2ar.json", "test_ar2en.json"):
        rows += json.loads((tmp_path / "data" / name).read_text(encoding="utf-8"))
    assert any(row["input"] == "hello" and row["output"] == "ازيك" for row in rows)
