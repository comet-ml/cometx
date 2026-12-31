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

import argparse
import base64
import json
import unittest
from unittest.mock import MagicMock, patch

import pytest

from cometx.cli.migrate_users import (
    _add_member,
    _get_existing_workspaces,
    _resolve_server_url,
    migrate_users,
)


def _make_new_style_key(base_url):
    payload = json.dumps({"baseUrl": base_url}).encode()
    encoded = base64.b64encode(payload).decode().rstrip("=")
    return f"abc123*{encoded}"


class TestResolveServerUrl:
    def test_explicit_url_takes_priority(self):
        key = _make_new_style_key("https://encoded.example.com")
        assert (
            _resolve_server_url(key, "https://explicit.example.com")
            == "https://explicit.example.com"
        )

    def test_explicit_url_trailing_slash_stripped(self):
        assert (
            _resolve_server_url("anykey", "https://example.com/")
            == "https://example.com"
        )

    def test_explicit_url_allows_http_on_prem(self):
        # On-prem Comet servers are reached over plain http, and admin_api_url /
        # _RequestsClient.get both accept it -- --url must not be stricter.
        assert (
            _resolve_server_url("anykey", "http://comet.internal.corp")
            == "http://comet.internal.corp"
        )

    @pytest.mark.parametrize(
        "url",
        [
            "ftp://example.com",  # non-http(s) scheme
            "example.com",  # no scheme/netloc
            "https://",  # empty netloc
        ],
    )
    def test_explicit_url_malformed_exits(self, url):
        with pytest.raises(SystemExit):
            _resolve_server_url("anykey", url)

    def test_new_style_key_decoded(self):
        key = _make_new_style_key("https://self-hosted.example.com")
        assert _resolve_server_url(key) == "https://self-hosted.example.com"

    def test_new_style_key_trailing_slash_stripped(self):
        key = _make_new_style_key("https://self-hosted.example.com/")
        assert _resolve_server_url(key) == "https://self-hosted.example.com"

    def test_old_style_key_exits(self):
        with pytest.raises(SystemExit):
            _resolve_server_url("oldstylekey")

    def test_malformed_new_style_key_exits(self):
        with pytest.raises(SystemExit):
            _resolve_server_url("abc*notvalidbase64!!!")

    def test_new_style_key_missing_base_url_exits(self):
        payload = json.dumps({"other": "value"}).encode()
        encoded = base64.b64encode(payload).decode()
        key = f"abc*{encoded}"
        with pytest.raises(SystemExit):
            _resolve_server_url(key)


class TestGetExistingWorkspaces:
    @patch("cometx.cli.migrate_users.requests.get")
    def test_flat_list_response(self, mock_get):
        mock_get.return_value.json.return_value = ["ws1", "ws2"]
        mock_get.return_value.raise_for_status = MagicMock()
        result = _get_existing_workspaces("https://example.com", {})
        assert result == {"ws1", "ws2"}

    @patch("cometx.cli.migrate_users.requests.get")
    def test_dict_list_response(self, mock_get):
        mock_get.return_value.json.return_value = [{"name": "ws1"}, {"name": "ws2"}]
        mock_get.return_value.raise_for_status = MagicMock()
        result = _get_existing_workspaces("https://example.com", {})
        assert result == {"ws1", "ws2"}

    @patch("cometx.cli.migrate_users.requests.get")
    def test_workspace_names_dict_response(self, mock_get):
        mock_get.return_value.json.return_value = {"workspaceNames": ["ws1", "ws2"]}
        mock_get.return_value.raise_for_status = MagicMock()
        result = _get_existing_workspaces("https://example.com", {})
        assert result == {"ws1", "ws2"}

    @patch("cometx.cli.migrate_users.requests.get")
    def test_workspace_names_dict_with_dict_entries(self, mock_get):
        mock_get.return_value.json.return_value = {
            "workspaceNames": [{"name": "ws1"}, {"name": "ws2"}]
        }
        mock_get.return_value.raise_for_status = MagicMock()
        result = _get_existing_workspaces("https://example.com", {})
        assert result == {"ws1", "ws2"}


class TestAddMember:
    @patch("cometx.cli.migrate_users.requests.post")
    def test_success(self, mock_post):
        mock_post.return_value.status_code = 200
        status, error = _add_member(
            "http://example.com/add", {}, "user@example.com", "ws1"
        )
        assert status == "added"
        assert error is None

    @patch("cometx.cli.migrate_users.requests.post")
    def test_already_member(self, mock_post):
        mock_post.return_value.status_code = 400
        mock_post.return_value.json.return_value = {"msg": "already member of ws1"}
        status, error = _add_member(
            "http://example.com/add", {}, "user@example.com", "ws1"
        )
        assert status == "already_member"
        assert error is None

    @patch("cometx.cli.migrate_users.requests.post")
    def test_failure(self, mock_post):
        mock_post.return_value.status_code = 403
        mock_post.return_value.json.return_value = {"msg": "forbidden"}
        status, error = _add_member(
            "http://example.com/add", {}, "user@example.com", "ws1"
        )
        assert status == "failed"
        assert error["status"] == 403

    @patch("cometx.cli.migrate_users.requests.post")
    def test_request_exception(self, mock_post):
        import requests as req

        mock_post.side_effect = req.exceptions.ConnectionError(
            "Max retries exceeded with url: https://user:pass@example.com/add"
        )
        status, error = _add_member(
            "http://example.com/add", {}, "user@example.com", "ws1"
        )
        assert status == "failed"
        assert error["status"] == "exception"
        assert error["error"] == "ConnectionError"
        assert "user:pass" not in error["detail"]
        assert "example.com/add" in error["detail"]


class TestMigrateUsersDryRun:
    def _make_args(self, **kwargs):
        defaults = dict(
            api_key="dest-key",
            url=None,
            source_api_key="source-key",
            source_url=None,
            chargeback_report=None,
            create_workspaces=False,
            dry_run=True,
            failures_output="failures.json",
        )
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    @patch(
        "cometx.cli.migrate_users._resolve_server_url",
        return_value="https://dest.example.com",
    )
    @patch("cometx.cli.migrate_users._fetch_chargeback_report")
    @patch("builtins.print")
    def test_dry_run_no_api_calls(self, mock_print, mock_fetch, mock_resolve):
        mock_fetch.return_value = {
            "workspaces": [
                {
                    "name": "ws1",
                    "members": [
                        {"email": "alice@example.com", "userName": "alice"},
                        {"email": "bob@example.com", "userName": "bob"},
                    ],
                }
            ]
        }
        with patch("cometx.cli.migrate_users.requests.post") as mock_post:
            migrate_users(self._make_args())
            mock_post.assert_not_called()

    @patch(
        "cometx.cli.migrate_users._resolve_server_url",
        return_value="https://dest.example.com",
    )
    @patch("cometx.cli.migrate_users._fetch_chargeback_report")
    @patch("builtins.print")
    def test_dry_run_prints_per_user(self, mock_print, mock_fetch, mock_resolve):
        mock_fetch.return_value = {
            "workspaces": [
                {
                    "name": "ws1",
                    "members": [
                        {"email": "alice@example.com", "userName": "alice"},
                    ],
                }
            ]
        }
        migrate_users(self._make_args())
        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "alice@example.com" in printed
        assert "ws1" in printed

    @patch(
        "cometx.cli.migrate_users._resolve_server_url",
        return_value="https://dest.example.com",
    )
    @patch("cometx.cli.migrate_users._fetch_chargeback_report")
    @patch("builtins.print")
    def test_dry_run_skips_no_email(self, mock_print, mock_fetch, mock_resolve):
        mock_fetch.return_value = {
            "workspaces": [
                {
                    "name": "ws1",
                    "members": [
                        {"email": None, "userName": "noemail"},
                    ],
                }
            ]
        }
        migrate_users(self._make_args())
        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "noemail" in printed
        assert "no email" in printed

    def test_no_source_key_without_chargeback_report_exits(self):
        args = self._make_args(source_api_key=None, chargeback_report=None)
        with pytest.raises(SystemExit):
            migrate_users(args)

    @patch(
        "cometx.cli.migrate_users._resolve_server_url",
        return_value="comet.example.com",  # no scheme -> admin_api_url raises
    )
    @patch("builtins.print")
    def test_malformed_source_url_exits_cleanly(self, mock_print, mock_resolve):
        # A source_url without a scheme (e.g. from an API key's embedded
        # baseUrl, which isn't validated up front) makes admin_api_url raise
        # ValueError. That must surface as a clean [ERROR] + exit(1), not an
        # uncaught traceback.
        with pytest.raises(SystemExit):
            migrate_users(self._make_args())
        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "Invalid source server URL" in printed

    @patch(
        "cometx.cli.migrate_users._resolve_server_url",
        return_value="https://comet.example.com",
    )
    @patch("cometx.cli.migrate_users._fetch_chargeback_report")
    @patch("builtins.print")
    def test_non_json_response_is_not_reported_as_a_bad_url(
        self, mock_print, mock_fetch, mock_resolve
    ):
        # response.json() raises json.JSONDecodeError (a ValueError subclass)
        # when the endpoint answers 2xx with an HTML login page. That must not
        # be misreported as a malformed source URL.
        mock_fetch.side_effect = json.JSONDecodeError("Expecting value", "<html>", 0)
        with pytest.raises(SystemExit):
            migrate_users(self._make_args())
        printed = " ".join(str(c) for c in mock_print.call_args_list)
        assert "did not return JSON" in printed
        assert "Invalid source server URL" not in printed


if __name__ == "__main__":
    unittest.main()


class TestNoCredentialsInOutput:
    """Nothing secret reaches the terminal or the failures file.

    The destination key's secret part and the credentials in its embedded base
    URL must never be printed, even when every request fails with an error
    that quotes the URL.
    """

    SECRET = "dest-secret-part"
    USERINFO = "admin:hunter2"

    def test_failed_run_prints_no_secret(self, tmp_path, capsys):
        import requests as req

        dest_key = _make_new_style_key(
            f"https://{self.USERINFO}@dest.example.com"
        ).replace("abc123", self.SECRET)
        failures_file = tmp_path / "failures.json"
        args = argparse.Namespace(
            api_key=dest_key,
            url=None,
            source_api_key=None,
            source_url=None,
            chargeback_report="report.json",
            create_workspaces=False,
            dry_run=False,
            failures_output=str(failures_file),
        )
        report = {
            "workspaces": [
                {
                    "name": "ws1",
                    "members": [{"email": "alice@example.com", "userName": "alice"}],
                }
            ]
        }

        def fail(url, **kwargs):
            raise req.exceptions.ConnectionError(
                f"Max retries exceeded with url: {url}"
            )

        with patch(
            "cometx.cli.migrate_users._load_chargeback_report", return_value=report
        ), patch("cometx.cli.migrate_users.requests.post", side_effect=fail):
            migrate_users(args)

        printed = capsys.readouterr().out
        saved = failures_file.read_text()
        lines = printed.splitlines()
        assert "Destination URL: https://***@dest.example.com" in lines
        assert (
            "  [FAIL] 'alice@example.com' -> 'ws1' — exception: ConnectionError"
            in lines
        )
        for secret in (self.SECRET, self.USERINFO):
            assert secret not in printed
            assert secret not in saved

    @pytest.mark.parametrize("body_type", ["json", "nested json", "text"])
    def test_error_body_that_echoes_the_request_is_redacted(
        self, tmp_path, capsys, body_type
    ):
        dest_key = _make_new_style_key(
            f"https://{self.USERINFO}@dest.example.com"
        ).replace("abc123", self.SECRET)
        failures_file = tmp_path / "failures.json"
        args = argparse.Namespace(
            api_key=dest_key,
            url=None,
            source_api_key=None,
            source_url=None,
            chargeback_report="report.json",
            create_workspaces=False,
            dry_run=False,
            failures_output=str(failures_file),
        )
        report = {
            "workspaces": [
                {
                    "name": "ws1",
                    "members": [{"email": "alice@example.com", "userName": "alice"}],
                }
            ]
        }

        def echo(url, headers, **kwargs):
            text = f"forbidden: {url} Authorization: {headers['Authorization']}"
            response = MagicMock(status_code=403, text=text)
            if body_type == "json":
                response.json.return_value = {"msg": text, "code": 7}
            elif body_type == "nested json":
                response.json.return_value = {"errors": [{"msg": text}], "code": 7}
            else:
                response.json.side_effect = ValueError("not JSON")
            return response

        with patch(
            "cometx.cli.migrate_users._load_chargeback_report", return_value=report
        ), patch("cometx.cli.migrate_users.requests.post", side_effect=echo):
            migrate_users(args)

        printed = capsys.readouterr().out
        saved = failures_file.read_text()
        lines = printed.splitlines()
        assert "  [FAIL] 'alice@example.com' -> 'ws1' — 403: Forbidden" in lines
        assert "forbidden: https://***@dest.example.com/api" in saved
        assert "Authorization: ***" in saved
        for output in (printed, saved):
            for secret in (dest_key, self.SECRET, self.USERINFO):
                assert secret not in output
        if body_type != "text":
            assert json.loads(saved)[0]["error"]["code"] == 7
