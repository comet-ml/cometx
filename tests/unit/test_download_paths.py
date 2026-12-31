# -*- coding: utf-8 -*-
# ****************************************
#                               __
#    _________  ____ ___  ___  / /__  __
#   / ___/ __ \/ __ `__ \/ _ \/ __/ |/ /
#  / /__/ /_/ / / / / / /  __/ /_ >   <
#  \___/\____/_/ /_/ /_/\___/\__//_/|_/
#
#     Copyright (c) 2023-2024 Cometx
#  Development Team. All rights reserved.
# ****************************************

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from cometx.cli.copy import CopyManager
from cometx.framework.comet import download_manager

UP = "../"


class FakeExperiment:
    workspace = "workspace"
    id = key = "experiment-key"

    def __init__(self, assets=(), name="experiment-name", project_name="project"):
        self.assets = assets
        self.name = name
        self.project_name = project_name

    def get_asset_list(self, asset_type="all"):
        return [dict(asset) for asset in self.assets]

    def get_asset(self, asset_id):
        return asset_id.encode()


def make_asset(filename, asset_type="asset", link=None):
    return {
        "assetId": "content",
        "fileName": filename,
        "type": asset_type,
        "step": None,
        "remote": link is not None,
        "link": link,
    }


@pytest.fixture
def sandbox(tmp_path):
    """A download folder deep enough that anything escaping it stays in tmp_path."""
    output = tmp_path / "a" / "b" / "c" / "d" / "e" / "f" / "g" / "h" / "output"
    output.mkdir(parents=True)
    return output


@pytest.fixture
def manager():
    with patch.object(download_manager, "API"):
        yield download_manager.DownloadManager()


def download(manager, experiment, output, **kwargs):
    manager.api.get.return_value = experiment
    kwargs.setdefault("include", ["assets"])
    manager.download("workspace/project/experiment", output=str(output), **kwargs)
    manager.end()


def list_files(folder):
    return sorted(
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file()
    )


def assert_nothing_outside(tmp_path, output):
    outside = [
        path
        for path in tmp_path.rglob("*")
        if path != output and output not in path.parents and path not in output.parents
    ]
    assert outside == []


ASSETS_FOLDER = "workspace/project/experiment-key/assets/"

UNSAFE_NAMES = [
    UP + "file.txt",
    UP * 7 + "file.txt",
    UP * 13 + "file.txt",
    "folder/" + UP * 7 + "file.txt",
    "/" + UP * 13 + "file.txt",
    "..\\file.txt",
    "..",
]


@pytest.mark.parametrize("link", [None, "http://host/file.txt"])
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("filename", UNSAFE_NAMES)
def test_download_assets__unsafe_name__refused_and_reported(
    manager, sandbox, tmp_path, capsys, filename, flat, link
):
    experiment = FakeExperiment([make_asset(filename, link=link), make_asset("ok.txt")])

    with patch.object(download_manager.urllib.request, "urlretrieve") as urlretrieve:
        download(manager, experiment, sandbox, flat=flat)

    urlretrieve.assert_not_called()
    assert_nothing_outside(tmp_path, sandbox)
    prefix = "" if flat else ASSETS_FOLDER
    ok = "ok.txt" if flat else "asset/ok.txt"
    assert list_files(sandbox) == sorted(
        [prefix + "assets_metadata.jsonl", prefix + ok]
    )
    out = capsys.readouterr().out
    assert repr(filename) in out
    assert "1 asset(s) were refused" in out


@pytest.mark.parametrize("link", [None, "http://host/file.txt"])
@pytest.mark.parametrize("asset_type", [UP * 2, UP * 6, "a/" + UP * 7, "ABSOLUTE"])
def test_download_assets__unsafe_type__refused_and_reported(
    manager, sandbox, tmp_path, capsys, asset_type, link
):
    if asset_type == "ABSOLUTE":
        asset_type = str(tmp_path / "elsewhere")
    experiment = FakeExperiment([make_asset("file.txt", asset_type, link)])

    with patch.object(download_manager.urllib.request, "urlretrieve") as urlretrieve:
        download(manager, experiment, sandbox)

    urlretrieve.assert_not_called()
    assert_nothing_outside(tmp_path, sandbox)
    assert list_files(sandbox) == [ASSETS_FOLDER + "assets_metadata.jsonl"]
    out = capsys.readouterr().out
    assert repr(asset_type) in out
    assert "1 asset(s) were refused" in out


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("file.txt", "file.txt"),
        ("folder/file.txt", "folder/file.txt"),
        ("/folder/file.txt", "folder/file.txt"),
        ("12:30.txt", "12-30.txt"),
        ("..file..txt", "..file..txt"),
    ],
)
def test_download_assets__safe_name__lands_where_it_did_before(
    manager, sandbox, capsys, filename, expected
):
    download(manager, FakeExperiment([make_asset(filename)]), sandbox)

    path = sandbox / ASSETS_FOLDER / "asset" / expected
    assert path.read_bytes() == b"content"
    assert "refused" not in capsys.readouterr().out


def test_download_assets__remote_name_with_leading_slash__stays_inside(
    manager, sandbox
):
    experiment = FakeExperiment([make_asset("/a/file.txt", link="http://host/x")])

    with patch.object(download_manager.urllib.request, "urlretrieve") as urlretrieve:
        download(manager, experiment, sandbox)

    urlretrieve.assert_called_once_with(
        "http://host/x", str(sandbox / ASSETS_FOLDER / "asset" / "a/file.txt")
    )


@pytest.mark.parametrize(
    "filename, asset_type", [(UP * 13 + "file.txt", "asset"), ("file.txt", UP * 6)]
)
def test_download_asset__unsafe_name_or_type__refused_and_reported(
    manager, sandbox, tmp_path, capsys, filename, asset_type
):
    experiment = FakeExperiment([make_asset(filename, asset_type)])
    # Sets the manager's options without downloading any asset
    download(manager, experiment, sandbox, include=["others"], ignore=["others"])
    manager.root = str(sandbox)

    manager.download_asset(experiment, filename)

    assert_nothing_outside(tmp_path, sandbox)
    assert list_files(sandbox) == []
    assert repr(filename) in capsys.readouterr().out


@pytest.mark.parametrize("name", [UP * 4 + "evil", "ABSOLUTE", ".."])
def test_download__unsafe_experiment_name__uses_the_key(
    manager, sandbox, tmp_path, capsys, name
):
    if name == "ABSOLUTE":
        name = str(tmp_path / "elsewhere")
    experiment = FakeExperiment([make_asset("file.txt")], name=name)

    download(manager, experiment, sandbox, use_name=True)

    assert_nothing_outside(tmp_path, sandbox)
    assert ASSETS_FOLDER + "asset/file.txt" in list_files(sandbox)
    assert capsys.readouterr().out.count("WARNING: experiment name") == 1


def test_download__safe_experiment_name__is_used(manager, sandbox):
    experiment = FakeExperiment([make_asset("file.txt")], name="group/run 1")

    download(manager, experiment, sandbox, use_name=True)

    folder = "workspace/project/group/run 1/assets/"
    assert folder + "asset/file.txt" in list_files(sandbox)


def test_download_experiment__unsafe_project_name__raises(manager, sandbox, tmp_path):
    experiment = FakeExperiment(
        [make_asset("file.txt")], project_name=UP * 3 + "elsewhere"
    )

    with pytest.raises(ValueError, match="project name"):
        download(manager, experiment, sandbox)

    assert_nothing_outside(tmp_path, sandbox)
    assert list_files(sandbox) == []


def test_download_workspace__unsafe_project_name__skips_only_that_project(
    manager, sandbox, tmp_path, capsys
):
    unsafe = UP * 3 + "elsewhere"
    manager.api.get_workspaces.return_value = ["workspace"]
    manager.api.get_projects.return_value = [unsafe, "project"]
    manager.api.get_project.side_effect = lambda workspace, name: {"projectName": name}
    manager.api.get_project_notes.return_value = "notes"
    manager.api.get_experiments.return_value = []

    manager.download("workspace", output=str(sandbox))

    assert_nothing_outside(tmp_path, sandbox)
    assert list_files(sandbox) == [
        "workspace/project/project_metadata.json",
        "workspace/project/project_notes.md",
    ]
    assert repr(unsafe) in capsys.readouterr().out


@pytest.fixture
def copy_manager():
    with patch.object(CopyManager, "__init__", return_value=None):
        manager = CopyManager()
    manager.ignore = []
    manager.debug = False
    manager.missing_files_count = 0
    manager.refused_files_count = 0
    manager._log_asset_filename = MagicMock(return_value={"assetId": "new"})
    return manager


@pytest.mark.parametrize(
    "filename, asset_type",
    [(UP * 4 + "secret.txt", "asset"), ("secret.txt", UP * 2), ("secret.txt", "ABS")],
)
def test_copy__unsafe_name_or_type__file_is_not_read(
    copy_manager, tmp_path, capsys, filename, asset_type
):
    (tmp_path / "secret.txt").write_text("secret")
    assets = tmp_path / "experiment" / "assets"
    (assets / "asset").mkdir(parents=True)
    if asset_type == "ABS":
        asset_type = str(tmp_path)

    copy_manager.log_assets(
        MagicMock(), str(assets), [make_asset(filename, asset_type)]
    )

    copy_manager._log_asset_filename.assert_not_called()
    assert copy_manager.refused_files_count == 1
    assert copy_manager.missing_files_count == 0
    assert repr(filename) in capsys.readouterr().out


def test_copy__downloaded_assets__are_found(manager, copy_manager, sandbox):
    names = ["file.txt", "folder/file.txt", "/abs/file.txt", "12:30.txt"]
    download(manager, FakeExperiment([make_asset(name) for name in names]), sandbox)
    assets = sandbox / ASSETS_FOLDER
    with open(assets / "assets_metadata.jsonl") as fp:
        metadata = [json.loads(line) for line in fp]

    copy_manager.log_assets(MagicMock(), str(assets), metadata)

    logged = [call.args[3] for call in copy_manager._log_asset_filename.call_args_list]
    assert [os.path.relpath(path, assets / "asset") for path in logged] == [
        "file.txt",
        "folder/file.txt",
        "abs/file.txt",
        "12-30.txt",
    ]
    assert copy_manager.missing_files_count == 0
