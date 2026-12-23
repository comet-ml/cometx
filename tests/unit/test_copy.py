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

import json
from unittest.mock import patch

import pytest

from cometx.cli import copy


@pytest.fixture
def manager():
    with patch.object(copy, "API"):
        manager = copy.CopyManager(max_concurrent_uploads=1, debug=True)
    manager.api.get_workspaces.return_value = ["dst"]
    manager.api.get_projects.return_value = []
    yield manager
    manager.shutdown_upload_workers()
    manager.cleanup()


@pytest.fixture
def source(tmp_path):
    """A workspace folder laid out as `cometx download WORKSPACE` writes it."""
    for project, public in [("project-a", True), ("project-b", False)]:
        folder = tmp_path / "src" / project
        (folder / "experiment").mkdir(parents=True)
        metadata = {"projectDescription": f"About {project}", "public": public}
        (folder / "project_metadata.json").write_text(json.dumps(metadata))
        (folder / "project_notes.md").write_text("Some notes")
    return tmp_path


def run_copy(manager, root, source, destination):
    """Copy, returning the created projects and the copied (folder, project) pairs."""
    manager.path = str(root)
    with patch.object(manager, "copy_experiment_to") as copy_experiment_to:
        manager.copy(
            source, destination, symlink=False, ignore=[], debug=True, sync=False
        )
    created = {
        call.args: call.kwargs for call in manager.api.create_project.call_args_list
    }
    copied = sorted(
        (call.args[0].rsplit("src", 1)[1].replace("\\", "/"), call.args[2])
        for call in copy_experiment_to.call_args_list
    )
    return created, copied


def test_copy_workspace_keeps_project_metadata(manager, source):
    created, _ = run_copy(manager, source, "src", "dst")

    assert created == {
        ("dst", "project-a"): {
            "project_description": "About project-a",
            "public": True,
        },
        ("dst", "project-b"): {
            "project_description": "About project-b",
            "public": False,
        },
    }


def test_copy_workspace_only_copies_experiment_folders(manager, source):
    _, copied = run_copy(manager, source, "src", "dst")

    assert copied == [
        ("/project-a/experiment", "project-a"),
        ("/project-b/experiment", "project-b"),
    ]


def test_copy_project_keeps_project_metadata(manager, source):
    created, copied = run_copy(manager, source, "src/project-a", "dst/renamed")

    assert created == {
        ("dst", "renamed"): {
            "project_description": "About project-a",
            "public": True,
        }
    }
    assert copied == [("/project-a/experiment", "renamed")]
