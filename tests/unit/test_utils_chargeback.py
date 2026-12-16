from unittest.mock import MagicMock

import pytest


def test_fetch_chargeback_builds_url_and_returns_json():
    from cometx.utils import fetch_chargeback_report

    api = MagicMock()
    api.config = {"comet.url_override": "https://comet.example.com/"}
    api.api_key = "KEY"
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"workspaces": [], "users": {}}
    api._client.get.return_value = resp

    out = fetch_chargeback_report(api)

    assert out == {"workspaces": [], "users": {}}
    called_url = api._client.get.call_args[0][0]
    assert called_url == "https://comet.example.com/api/admin/chargeback/report"


def test_fetch_chargeback_appends_report_month():
    from cometx.utils import fetch_chargeback_report

    api = MagicMock()
    api.config = {"comet.url_override": "https://comet.example.com"}
    api.api_key = "KEY"
    resp = MagicMock(status_code=200)
    resp.json.return_value = {}
    api._client.get.return_value = resp

    fetch_chargeback_report(api, report_month="2026-06")

    called_url = api._client.get.call_args[0][0]
    assert called_url == "https://comet.example.com/api/admin/chargeback/report"
    # reportMonth is now passed as a query param (URL-encoded by the client),
    # not interpolated into the URL string.
    assert api._client.get.call_args.kwargs["params"] == {"reportMonth": "2026-06"}


def test_fetch_chargeback_allows_http_on_prem_base():
    # On-prem Comet servers are reached over plain http (documented in
    # MIGRATIONS.md / README.md); http must not be rejected.
    from cometx.utils import fetch_chargeback_report

    api = MagicMock()
    api.config = {"comet.url_override": "http://comet.internal.corp"}
    api.api_key = "KEY"
    resp = MagicMock(status_code=200)
    resp.json.return_value = {}
    api._client.get.return_value = resp

    fetch_chargeback_report(api)

    called_url = api._client.get.call_args[0][0]
    assert called_url == "http://comet.internal.corp/api/admin/chargeback/report"


@pytest.mark.parametrize(
    "override, expected",
    [
        # The SDK's url_override ends in /clientlib/: the admin API is served
        # beside it, not under it (/clientlib/api/admin/... 404s).
        (
            "https://comet.x.com/clientlib/",
            "https://comet.x.com/api/admin/chargeback/report",
        ),
        # A real deployment prefix in front of /clientlib is kept.
        (
            "https://comet.x.com/comet/clientlib/",
            "https://comet.x.com/comet/api/admin/chargeback/report",
        ),
        # ...and a prefix without /clientlib is kept as-is.
        (
            "https://comet.x.com/comet/",
            "https://comet.x.com/comet/api/admin/chargeback/report",
        ),
        # Only a whole trailing segment is dropped, not a lookalike.
        (
            "https://comet.x.com/myclientlib/",
            "https://comet.x.com/myclientlib/api/admin/chargeback/report",
        ),
    ],
)
def test_fetch_chargeback_url_prefix_handling(override, expected):
    from cometx.utils import fetch_chargeback_report

    api = MagicMock()
    api.config = {"comet.url_override": override}
    api.api_key = "KEY"
    resp = MagicMock(status_code=200)
    resp.json.return_value = {}
    api._client.get.return_value = resp

    fetch_chargeback_report(api)

    called_url = api._client.get.call_args[0][0]
    assert called_url == expected


@pytest.mark.parametrize(
    "base",
    [
        "ftp://comet.example.com",  # non-http(s) scheme
        "comet.example.com",  # no scheme/netloc
        "https://",  # empty netloc
        "",  # empty
    ],
)
def test_fetch_chargeback_rejects_malformed_base(base):
    from cometx.utils import InvalidServerURLError, fetch_chargeback_report

    api = MagicMock()
    api.config = {"comet.url_override": base}
    api.api_key = "KEY"

    # A distinct subclass of ValueError so callers can separate a URL problem
    # from json.JSONDecodeError raised by response.json() (see below).
    with pytest.raises(InvalidServerURLError):
        fetch_chargeback_report(api)
    api._client.get.assert_not_called()


def test_invalid_server_url_error_is_distinct_from_json_decode_error():
    # Both are ValueErrors, but a non-JSON 2xx body (SSO/proxy login page) is
    # NOT a URL problem, so `except InvalidServerURLError` must not catch it.
    import json

    from cometx.utils import InvalidServerURLError, fetch_chargeback_report

    api = MagicMock()
    api.config = {"comet.url_override": "https://comet.example.com"}
    api.api_key = "KEY"
    resp = MagicMock(status_code=200)
    resp.json.side_effect = json.JSONDecodeError("Expecting value", "<html>", 0)
    api._client.get.return_value = resp

    assert issubclass(InvalidServerURLError, ValueError)
    with pytest.raises(json.JSONDecodeError):
        fetch_chargeback_report(api)


def test_fetch_chargeback_rejects_malformed_host_override():
    from cometx.utils import InvalidServerURLError, fetch_chargeback_report

    api = MagicMock()
    api.config = {"comet.url_override": "https://comet.example.com"}
    api.api_key = "KEY"

    with pytest.raises(InvalidServerURLError):
        fetch_chargeback_report(api, host="not-a-url")
    api._client.get.assert_not_called()


def test_fetch_chargeback_requests_anonymized_report():
    from cometx.utils import fetch_chargeback_report

    api = MagicMock()
    api.config = {"comet.url_override": "https://comet.example.com"}
    api.api_key = "KEY"
    resp = MagicMock(status_code=200)
    resp.json.return_value = {}
    api._client.get.return_value = resp

    fetch_chargeback_report(api, anonymize=True)

    assert api._client.get.call_args.kwargs["params"] == {"anonymize": "true"}
