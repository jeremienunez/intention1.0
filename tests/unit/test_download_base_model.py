from unittest.mock import create_autospec

import huggingface_hub

from scripts import download_base_model


def test_download_call_matches_huggingface_hub(monkeypatch, tmp_path):
    """
    The call must fit the installed huggingface_hub, without any download.
    """
    fake = create_autospec(huggingface_hub.snapshot_download)
    monkeypatch.setattr(download_base_model, "snapshot_download", fake)
    monkeypatch.chdir(tmp_path)
    download_base_model.main()
    fake.assert_called_once_with(
        repo_id="Qwen/Qwen2.5-Math-7B",
        local_dir="models/base/qwen2.5-math-7b",
    )
