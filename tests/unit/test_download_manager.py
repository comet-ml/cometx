# -*- coding: utf-8 -*-
# ****************************************
#                              __
#   _________  ____ ___  ___  / /__  __
#  / ___/ __ \/ __ `__ \/ _ \/ __/ |/_/
# / /__/ /_/ / / / / / /  __/ /__>  <
# \___/\____/_/ /_/ /_/\___/\__/_/|_|
#
#
#  Copyright (c) 2022 Cometx Development
#      Team. All rights reserved.
# ****************************************

import threading
from unittest.mock import patch

import pytest

from cometx.framework.comet import download_manager


class FakeExperiment:
    workspace = "workspace"
    project_name = "project"
    id = key = name = "experiment"

    def __init__(self, assets):
        self.assets = assets
        self.requested = []

    def get_asset_list(self, asset_type="all"):
        return [dict(asset) for asset in self.assets]

    def get_asset(self, asset_id):
        self.requested.append(asset_id)
        return asset_id.encode()


def make_asset(asset_id, filename, link=None):
    return {
        "assetId": asset_id,
        "fileName": filename,
        "type": "asset",
        "step": None,
        "remote": link is not None,
        "link": link,
    }


@pytest.fixture
def manager():
    with patch.object(download_manager, "API"):
        yield download_manager.DownloadManager()


def download(manager, experiment, output, **kwargs):
    manager.api.get.return_value = experiment
    manager.download(
        "workspace/project/experiment",
        include=["assets"],
        output=str(output),
        flat=True,
        **kwargs,
    )


def test_download_assets_only_requests_assets_matching_filename(
    manager, tmp_path, capsys
):
    experiment = FakeExperiment(
        [make_asset("id-1", "model.pt"), make_asset("id-2", "big.bin")]
    )

    download(manager, experiment, tmp_path, filename=r"model\.pt$", max_workers=1)
    manager.end()

    assert experiment.requested == ["id-1"]
    assert [path.name for path in tmp_path.iterdir()] == ["model.pt"]
    assert "WARNING" not in capsys.readouterr().out


def test_download_assets_in_parallel_fetches_every_remote_asset(manager, tmp_path):
    names = ["a.txt", "b.txt", "c.txt"]
    experiment = FakeExperiment(
        [make_asset(name, name, link="http://host/" + name) for name in names]
    )
    all_submitted = threading.Event()
    submit_task_direct = manager.submit_task_direct

    def submit_and_hold(task):
        # Workers only start once every asset has been queued
        submit_task_direct(lambda: (all_submitted.wait(10), task()))

    with patch.object(manager, "submit_task_direct", submit_and_hold), patch.object(
        download_manager.urllib.request, "urlretrieve"
    ) as urlretrieve:
        download(manager, experiment, tmp_path, max_workers=2)
        all_submitted.set()
        manager.end()

    links = sorted(call.args[0] for call in urlretrieve.call_args_list)
    assert links == ["http://host/" + name for name in names]
