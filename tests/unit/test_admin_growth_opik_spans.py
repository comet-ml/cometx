"""Per-workspace Opik span counts and service accounts from the chargeback
report (OPIK-9297), and the fallback to per-user totals on older servers."""

from unittest.mock import MagicMock

import pytest

DATE = "2026-12-15"


def _chargeback():
    """A chargeback from a server that reports per-workspace spans. `bob` has
    lifetime spans and is a member of `fraud`, but `fraud` logged none this
    month: the per-user proxy would wrongly mark it as using Opik."""
    return {
        "opikSpanCount": 30,
        "opikSpanDataAvailableFrom": "2026-06-25",
        "opikSpanCountsThrough": "2026-12-14",
        "serviceAccounts": [
            {
                "name": "sa-risk",
                "opikSpanCount": 20,
                "workspaces": [{"name": "risk", "opikSpanCount": 20}],
            },
            {"name": "sa-idle", "opikSpanCount": 0, "workspaces": []},
        ],
        "workspaces": [
            {
                "name": "risk",
                "numberOfExperiments": 0,
                "projects": [],
                "members": [{"userName": "alice"}],
                "opikSpanCount": 30,
                "opikProjects": [{"id": "p1", "name": "agent", "opikSpanCount": 30}],
                "opikSpanUsers": [
                    {
                        "userName": "sa-risk",
                        "serviceAccount": True,
                        "opikSpanCount": 20,
                    },
                    {"userName": "alice", "opikSpanCount": 10},
                ],
            },
            {
                "name": "fraud",
                "numberOfExperiments": 4,
                "projects": [{"name": "models"}],
                "members": [{"userName": "bob"}],
                "opikSpanCount": 0,
                "opikProjects": [],
                "opikSpanUsers": [],
            },
        ],
        "users": {
            "licensedUsers": [
                {
                    "username": "alice",
                    "email": "a@x",
                    "opikSpanCount": 500,
                    "lastUsedAt": 1,
                },
                {
                    "username": "bob",
                    "email": "b@x",
                    "opikSpanCount": 70,
                    "lastUsedAt": 1,
                },
            ]
        },
    }


def _legacy_chargeback():
    cb = _chargeback()
    for key in (
        "opikSpanCount",
        "opikSpanDataAvailableFrom",
        "opikSpanCountsThrough",
        "serviceAccounts",
    ):
        cb.pop(key)
    for ws in cb["workspaces"]:
        for key in ("opikSpanCount", "opikProjects", "opikSpanUsers"):
            ws.pop(key)
    return cb


def _by_name(records):
    return {r.name: r for r in records}


def test_parse_workspaces_reads_month_spans_and_service_account_part():
    from cometx.cli.admin_growth_users import parse_workspaces, workspace_spans_reported

    ws = _by_name(parse_workspaces(_chargeback()))

    assert (ws["risk"].opik_span_count, ws["risk"].opik_service_account_span_count) == (
        30,
        20,
    )
    assert (
        ws["fraud"].opik_span_count,
        ws["fraud"].opik_service_account_span_count,
    ) == (0, 0)
    assert workspace_spans_reported(list(ws.values()))


def test_parse_workspaces_leaves_spans_unknown_on_older_servers_and_bad_values():
    from cometx.cli.admin_growth_users import parse_workspaces, workspace_spans_reported

    legacy = parse_workspaces(_legacy_chargeback())
    assert all(w.opik_span_count is None for w in legacy)
    assert all(w.opik_service_account_span_count is None for w in legacy)
    assert not workspace_spans_reported(legacy)

    malformed = parse_workspaces(
        {
            "workspaces": [
                {"name": "w", "opikSpanCount": "lots"},
                {"name": "v", "opikSpanCount": -1},
            ]
        }
    )
    assert [w.opik_span_count for w in malformed] == [None, None]


@pytest.mark.parametrize(
    "value, expected",
    [
        (5, 5),
        (0, 0),
        (5.0, 5),
        (5.5, None),
        (-1, None),
        (-1.0, None),
        (True, None),
        (False, None),
        ("5", None),
        (None, None),
    ],
)
def test_count_or_none(value, expected):
    from cometx.cli.admin_growth_users import _count_or_none

    assert _count_or_none(value) == expected


@pytest.mark.parametrize(
    "workspace, expected",
    [
        ({"opikSpanCount": True}, (None, None)),
        ({"opikSpanCount": 9.0}, (9, 0)),
        (
            {
                "opikSpanCount": 9,
                "opikSpanUsers": [
                    "sa-text-entry",
                    None,
                    {"userName": "sa-a", "serviceAccount": True, "opikSpanCount": 4.0},
                    {"userName": "sa-b", "serviceAccount": "true", "opikSpanCount": 2},
                    {"userName": "sa-c", "serviceAccount": 1, "opikSpanCount": 2},
                    {"userName": "alice", "opikSpanCount": 3},
                ],
            },
            (9, 4),
        ),
        (
            {
                "opikSpanCount": 9,
                "opikSpanUsers": [
                    {"userName": "sa-a", "serviceAccount": True, "opikSpanCount": 4},
                    {"userName": "sa-b", "serviceAccount": True, "opikSpanCount": "x"},
                ],
            },
            (9, None),
        ),
        (
            {
                "opikSpanCount": 9,
                "opikSpanUsers": [
                    {"userName": "alice", "opikSpanCount": "x"},
                ],
            },
            (9, 0),
        ),
    ],
    ids=[
        "bool-total",
        "whole-float-total",
        "only-entries-flagged-true-count",
        "unknown-service-count",
        "unknown-personal-count-ignored",
    ],
)
def test_parse_opik_spans_edge_cases(workspace, expected):
    from cometx.cli.admin_growth_users import _parse_opik_spans

    assert _parse_opik_spans(workspace) == expected


def test_classify_accounts_keeps_lifetime_split_when_a_service_part_is_unknown():
    from cometx.cli.admin_growth_users import (
        classify_accounts,
        parse_users,
        parse_workspaces,
    )

    chargeback = _chargeback()
    risk = next(w for w in chargeback["workspaces"] if w["name"] == "risk")
    for user in risk["opikSpanUsers"]:
        if user.get("serviceAccount") is True:
            user["opikSpanCount"] = "unknown"
    workspaces = parse_workspaces(chargeback)

    split = classify_accounts(parse_users(chargeback), {"sa-risk"}, workspaces)

    assert _by_name(workspaces)["risk"].opik_service_account_span_count is None
    assert split["spans_scope"] == "lifetime"
    # The per-user lifetime totals, as on an older server: the month's 20
    # service-account spans are not moved into "personal".
    assert split["personal"]["spans"] == 570
    assert split["service"]["spans"] == 0


def test_parse_opik_span_period():
    from cometx.cli.admin_growth_users import parse_opik_span_period

    assert parse_opik_span_period(_chargeback()) == {
        "data_available_from": "2026-06-25",
        "counts_through": "2026-12-14",
        "service_account_names": {"sa-risk", "sa-idle"},
    }
    assert parse_opik_span_period(_legacy_chargeback()) == {
        "data_available_from": None,
        "counts_through": None,
        "service_account_names": None,
    }


def test_platform_mix_uses_exact_workspace_spans_when_reported():
    from cometx.cli.admin_growth_users import (
        parse_users,
        parse_workspaces,
        platform_mix,
    )

    exact = platform_mix(parse_workspaces(_chargeback()), parse_users(_chargeback()))
    assert exact == {"em_only": 1, "opik_only": 1, "both": 0, "neither": 0}

    # Older server: bob's lifetime spans make `fraud` look like it uses Opik.
    legacy_cb = _legacy_chargeback()
    proxy = platform_mix(parse_workspaces(legacy_cb), parse_users(legacy_cb))
    assert proxy == {"em_only": 0, "opik_only": 1, "both": 1, "neither": 0}


def test_classify_accounts_splits_month_spans_from_workspaces():
    from cometx.cli.admin_growth_users import (
        classify_accounts,
        parse_users,
        parse_workspaces,
    )

    users = parse_users(_chargeback())

    split = classify_accounts(users, {"sa-risk"}, parse_workspaces(_chargeback()))
    assert split["personal"]["spans"] == 10
    assert split["service"]["spans"] == 20
    assert split["spans_scope"] == "report_month"

    legacy = classify_accounts(
        users, {"sa-risk"}, parse_workspaces(_legacy_chargeback())
    )
    assert legacy["personal"]["spans"] == 570
    assert legacy["service"]["spans"] == 0
    assert legacy["spans_scope"] == "lifetime"


def test_workspace_org_totals_opik_spans():
    from cometx.cli.admin_growth_users import parse_workspaces, workspace_org_totals

    assert workspace_org_totals(parse_workspaces(_chargeback()))["opik_spans"] == 30
    assert (
        workspace_org_totals(parse_workspaces(_legacy_chargeback()))["opik_spans"]
        is None
    )


def test_workspaces_csv_rows_carry_span_columns():
    from cometx.cli.admin_growth_csv import build_workspaces_rows
    from cometx.cli.admin_growth_users import parse_workspaces

    rows = {
        r[1]: r[-2:]
        for r in build_workspaces_rows(parse_workspaces(_chargeback()), DATE)
    }
    assert rows == {"risk": [30, 20], "fraud": [0, 0]}

    legacy = build_workspaces_rows(parse_workspaces(_legacy_chargeback()), DATE)
    assert all(r[-2:] == ["", ""] for r in legacy)


def test_org_kpis_carry_month_spans_and_dates():
    from cometx.cli.admin_growth_csv import collect_org_kpis
    from cometx.cli.admin_growth_users import (
        classify_accounts,
        parse_opik_span_period,
        parse_users,
        parse_workspaces,
    )

    cb = _chargeback()
    ws = parse_workspaces(cb)
    users = parse_users(cb)
    kpis = collect_org_kpis(
        users,
        ws,
        stats=None,
        growth=None,
        split=classify_accounts(users, {"sa-risk"}, ws),
        active_window_days=60,
        opik_span_period=parse_opik_span_period(cb),
    )
    by_name = {k[0]: k for k in kpis}
    assert by_name["opik_spans"][1] == 30
    assert by_name["opik_span_data_available_from"][3] == "2026-06-25"
    assert by_name["opik_span_counts_through"][3] == "2026-12-14"
    assert by_name["service_spans"][1] == 20
    assert by_name["spans_scope"][3] == "report_month"

    legacy_names = {
        k[0]
        for k in collect_org_kpis(
            [], parse_workspaces(_legacy_chargeback()), None, None, None, 60
        )
    }
    assert not {"opik_spans", "opik_span_data_available_from"} & legacy_names


def test_merge_service_account_names():
    from cometx.cli.admin_growth_report import _merge_service_account_names

    assert _merge_service_account_names(None, None) is None
    assert _merge_service_account_names(None, {"sa-a"}) == {"sa-a"}
    assert _merge_service_account_names({"svc"}, None) == {"svc"}
    assert _merge_service_account_names({"svc"}, {"sa-a"}) == {"svc", "sa-a"}
    assert _merge_service_account_names(set(), set()) == set()


def _build(monkeypatch, cb, admin_service_accounts):
    import cometx.cli.admin_growth_report as agr
    from cometx.cli.admin_growth_report import GrowthReporter

    api = MagicMock()
    api.config = {"comet.url_override": "https://c.example.com"}
    api.api_key = "K"
    api.get_workspaces.return_value = []
    monkeypatch.setattr(agr, "fetch_chargeback_report", lambda *a, **k: cb)
    monkeypatch.setattr(
        agr, "_fetch_service_accounts", lambda api: admin_service_accounts
    )
    reporter = GrowthReporter(
        api, window="7d", units="month", active_window="60d", leaderboard_top_n=5
    )
    return reporter, reporter.build([])


def _chart(data, section, chart_id):
    return next(c for c in data["sections"][section]["charts"] if c["id"] == chart_id)


def test_report_ranks_workspaces_by_exact_month_spans(monkeypatch):
    _, data = _build(monkeypatch, _chargeback(), admin_service_accounts=None)

    chart = _chart(data, "leaderboards", "chart-lb-ws-spans-top")
    assert chart["data"]["rows"] == [{"label": "risk", "value": 30}]
    assert "exact" in chart["hint"]


def test_report_splits_spans_with_service_accounts_from_the_chargeback(monkeypatch):
    # The admin service-accounts endpoint is unavailable: the chargeback's own
    # list still identifies the service accounts, so no regex guessing.
    reporter, data = _build(monkeypatch, _chargeback(), admin_service_accounts=None)

    chart = _chart(data, "personal_vs_service", "chart-personal-vs-service-spans")
    rows = {row["label"]: row["value"] for row in chart["data"]["rows"]}
    assert rows == {"Personal": 10, "Service": 20}
    assert "this month" in chart["hint"]
    assert "admin API" in chart["hint"]
    assert reporter.last_service_account_names() == {"sa-risk", "sa-idle"}


def test_report_keeps_the_per_user_proxy_on_older_servers(monkeypatch):
    _, data = _build(monkeypatch, _legacy_chargeback(), admin_service_accounts=set())

    chart = _chart(data, "leaderboards", "chart-lb-ws-spans-top")
    assert "proxy" in chart["hint"]
    assert {row["label"] for row in chart["data"]["rows"]} == {"risk", "fraud"}
