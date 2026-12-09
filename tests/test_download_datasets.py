# Kiểm thử việc tải, dùng lại file cục bộ và xử lý lỗi từ từng nguồn.

import sys
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import pytest

from scripts import prepare_datasets
from src.preprocessing import dataset_files
from src.preprocessing.dataset_downloads import (
    CARDHISTORY_FILES,
    CARDHISTORY_REPO,
    S6E11_COMPETITION,
    S6E11_FILES,
    download_cardhistory,
    download_s6e11,
)
from src.preprocessing.ieee_cis import (
    ARCHIVE_FILE,
    IDENTITY_FILE,
    TRANSACTION_FILE,
    download_ieee_cis,
)


def set_cli_arguments(monkeypatch, tmp_path, *arguments):
    monkeypatch.setattr(
        sys, "argv", ["prepare_datasets", *arguments, "--data-dir", str(tmp_path)],
    )


@pytest.mark.parametrize("fail_first", [False, True])
def test_all_downloads_every_raw_dataset_even_if_one_fails(
    monkeypatch, tmp_path, capsys, fail_first,
):
    requested = []

    def download(dataset, data_dir):
        requested.append((dataset, data_dir))
        if fail_first and len(requested) == 1:
            raise ValueError("Competition rules not accepted")
        return data_dir / "raw" / dataset

    monkeypatch.setattr(prepare_datasets, "download_raw_dataset", download)
    set_cli_arguments(monkeypatch, tmp_path, "all")
    if fail_first:
        with pytest.raises(SystemExit) as error:
            prepare_datasets.main()
        assert error.value.code == 1
    else:
        prepare_datasets.main()

    assert {dataset for dataset, _ in requested} == {
        "ulb", "sparkov", "ieee-cis", "s6e11", "cardhistory-fraud",
    }
    assert len(requested) == 5
    assert all(data_dir == tmp_path for _, data_dir in requested)
    output = capsys.readouterr()
    assert requested[-1][0] in output.out
    if fail_first:
        assert requested[0][0] in output.err
        assert "Competition rules not accepted" in output.err


@pytest.mark.parametrize(
    ("arguments", "expected_dataset"),
    [
        (("sparkov", "--download-only"), "sparkov"),
        (("s6e11",), "s6e11"),
        (("cardhistory-fraud",), "cardhistory-fraud"),
    ],
)
def test_cli_can_download_one_raw_dataset(monkeypatch, tmp_path, arguments, expected_dataset):
    requested = []

    def download(dataset, data_dir):
        requested.append((dataset, data_dir))
        return data_dir / "raw" / dataset

    monkeypatch.setattr(prepare_datasets, "download_raw_dataset", download)
    set_cli_arguments(monkeypatch, tmp_path, *arguments)
    prepare_datasets.main()

    assert requested == [(expected_dataset, tmp_path)]


@pytest.mark.parametrize(
    "arguments",
    [("all", "--rows", "5"), ("s6e11", "--seed", "1"), ("sparkov", "--download-only", "--cards", "3")],
)
def test_raw_only_rejects_sample_arguments(monkeypatch, tmp_path, arguments):
    def unexpected_download(*args):
        pytest.fail("Invalid arguments should stop before downloading")

    monkeypatch.setattr(prepare_datasets, "download_raw_dataset", unexpected_download)
    set_cli_arguments(monkeypatch, tmp_path, *arguments)

    with pytest.raises(SystemExit) as error:
        prepare_datasets.main()
    assert error.value.code == 2


def test_s6e11_extracts_named_files_and_reuses_complete_cache(monkeypatch, tmp_path):
    calls = []

    def kaggle(args, **kwargs):
        calls.append(args)
        assert args[:3] == ["kaggle", "competitions", "download"]
        assert S6E11_COMPETITION in args
        path_option = "-p" if "-p" in args else "--path"
        folder = Path(args[args.index(path_option) + 1])
        with ZipFile(folder / f"{S6E11_COMPETITION}.zip", "w") as archive:
            for filename in S6E11_FILES:
                archive.writestr(filename, "id\n1\n")
            archive.writestr("unrequested.csv", "never extracted")

    monkeypatch.setattr(dataset_files.subprocess, "run", kaggle)
    raw = download_s6e11(tmp_path)
    assert raw == tmp_path / "raw" / "s6e11"
    assert {path.name for path in raw.iterdir()} == {"train.csv", "test.csv", "sample_submission.csv"}
    assert all((raw / filename).read_text(encoding="utf-8") == "id\n1\n" for filename in S6E11_FILES)
    assert download_s6e11(tmp_path) == raw
    assert len(calls) == 1


def test_kaggle_failure_reports_the_cli_reason(monkeypatch, tmp_path):
    def kaggle(args, **kwargs):
        raise dataset_files.subprocess.CalledProcessError(
            1, args, output="403 - Forbidden\nYou must accept this competition's rules\n"
        )

    monkeypatch.setattr(dataset_files.subprocess, "run", kaggle)
    with pytest.raises(ValueError) as error:
        download_s6e11(tmp_path)
    message = str(error.value)
    assert "\n" not in message
    assert S6E11_COMPETITION in message
    assert "403 - Forbidden You must accept this competition's rules" in message
    assert not (tmp_path / "raw" / "s6e11").exists()


@pytest.mark.parametrize("complete", [True, False])
def test_cardhistory_only_publishes_a_complete_snapshot(monkeypatch, tmp_path, complete):
    calls = []

    def snapshot_download(repo_id, **kwargs):
        calls.append(repo_id)
        assert repo_id == CARDHISTORY_REPO
        assert kwargs.get("repo_type") == "dataset"
        assert kwargs.get("revision") not in {None, "", "main"}
        snapshot = Path(kwargs["local_dir"]) if kwargs.get("local_dir") else tmp_path / "hf-cache"
        filenames = CARDHISTORY_FILES if complete else tuple(CARDHISTORY_FILES)[:-1]
        for filename in filenames:
            path = snapshot / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"mock file")
        return str(snapshot)

    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    destination = tmp_path / "raw" / "cardhistory-fraud"
    if complete:
        assert download_cardhistory(tmp_path) == destination
        assert all((destination / filename).read_bytes() == b"mock file" for filename in CARDHISTORY_FILES)
        assert download_cardhistory(tmp_path) == destination
    else:
        with pytest.raises(ValueError):
            download_cardhistory(tmp_path)
        assert not destination.exists()
    assert calls == [CARDHISTORY_REPO]


def test_ieee_cis_fills_in_test_files_using_local_archive(monkeypatch, tmp_path):
    def unexpected_download(*args, **kwargs):
        pytest.fail("IEEE-CIS should reuse the existing archive")

    monkeypatch.setattr(dataset_files.subprocess, "run", unexpected_download)
    raw = tmp_path / "raw" / "ieee-cis"
    raw.mkdir(parents=True)
    train_files = (TRANSACTION_FILE, IDENTITY_FILE)
    other_files = ("test_transaction.csv", "test_identity.csv", "sample_submission.csv")
    for filename in train_files:
        (raw / filename).write_bytes(b"existing train file")
    with ZipFile(tmp_path / ARCHIVE_FILE, "w") as archive:
        for filename in (*train_files, *other_files):
            archive.writestr(filename, "from archive")

    assert download_ieee_cis(tmp_path, include_test=True) == raw
    assert all((raw / filename).read_bytes() == b"existing train file" for filename in train_files)
    assert all((raw / filename).read_bytes() == b"from archive" for filename in other_files)
