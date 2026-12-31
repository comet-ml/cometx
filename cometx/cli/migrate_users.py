#!/usr/bin/env python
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
"""
Migrate users into workspaces from a source environment to a destination
environment based on a chargeback report.

The chargeback report is fetched automatically from the source environment's
admin API, or you can provide a local JSON file with --chargeback-report.

Examples:

$ cometx migrate-users --api-key DEST_KEY --source-api-key SOURCE_KEY --dry-run
$ cometx migrate-users --api-key DEST_KEY --source-api-key SOURCE_KEY
$ cometx migrate-users --api-key DEST_KEY --chargeback-report /path/to/report.json
"""

import argparse
import base64
import http.client
import json
import os
import sys

import requests

from cometx.utils import (
    InvalidServerURLError,
    redact_url_userinfo,
    validate_server_base,
)

ADDITIONAL_ARGS = False


def get_parser_arguments(parser):
    parser.add_argument(
        "--api-key",
        help="API key for the destination environment (used to add workspace members). "
        "Falls back to COMET_API_KEY environment variable if not provided.",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--url",
        help="Base URL of the destination Comet environment (e.g. https://comet.example.com). "
        "Required for self-hosted instances when the API key does not encode the server URL.",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--source-api-key",
        help="API key for the source environment (used to fetch the chargeback report). "
        "Required unless --chargeback-report is given.",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--source-url",
        help="Base URL of the source Comet environment. "
        "Required for self-hosted instances when the source API key does not encode the server URL.",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--chargeback-report",
        help="Path to a local chargeback report JSON file (skips fetching from source environment)",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--create-workspaces",
        help="Create workspaces on the destination environment if they don't already exist",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--dry-run",
        help="Print what would happen without making any changes",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--failures-output",
        help="Path to write failed operations JSON (default: bulk_add_failures_by_email.json)",
        type=str,
        default="bulk_add_failures_by_email.json",
    )


def _resolve_server_url(api_key, explicit_url=None):
    """Return the server base URL.

    Priority:
    1. ``explicit_url`` (from --url / --source-url), if provided.
    2. URL encoded inside the API key (new-style keys contain ``*<base64>``).
    3. Error — no silent fallback to cloud URL.
    """
    if explicit_url:
        # One shared rule (`validate_server_base`) across all three call sites,
        # so --url, the request boundary, and admin_api_url can't drift into
        # accepting different bases. Requiring https here would have rejected
        # the on-prem http bases the other two accept -- and that an API key's
        # embedded baseUrl (branch 2 below) already passes through unchecked.
        # Checked up front so a typo fails before any request is issued.
        try:
            validate_server_base(explicit_url, label="--url/--source-url")
        except InvalidServerURLError as e:
            print("[ERROR] %s" % e)
            sys.exit(1)
        return explicit_url.rstrip("/")

    if "*" in api_key:
        try:
            _, encoded = api_key.split("*", 1)
            # base64 padding may be missing
            padding = (4 - len(encoded) % 4) % 4
            payload = json.loads(base64.b64decode(encoded + "=" * padding))
            return payload["baseUrl"].rstrip("/")
        except Exception:
            pass  # Fall through to error below

    print(
        "[ERROR] Cannot determine the server URL from the API key. "
        "Pass --url (destination) or --source-url (source) explicitly, "
        "e.g. --url https://comet.example.com"
    )
    sys.exit(1)


class _RequestsClient:
    """Minimal `api._client`-shaped wrapper around `requests`.

    Lets `fetch_chargeback_report` (which expects a comet_ml-API-like object)
    be reused here without pulling in comet_ml's own API key parsing, which
    doesn't apply to migrate-users' server_url/source_api_key inputs. Keeps
    the existing timeout and raise_for_status behavior so callers of
    `_fetch_chargeback_report` still see `requests.exceptions.RequestException`
    on HTTP errors.
    """

    def get(self, url, headers=None, params=None):
        # Defensive sanity check at the request boundary, using the same shared
        # rule as --url and admin_api_url: callers derive `url` from
        # operator-supplied --url/--source-url, so reject clearly-malformed
        # values rather than handing an arbitrary one to requests.get.
        validate_server_base(url, label="Request URL")
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        resp.raise_for_status()
        return resp


class _ApiShim:
    """Minimal comet_ml-API-shaped object for `fetch_chargeback_report`."""

    def __init__(self, url, key):
        self.config = {"comet.url_override": url}
        self.api_key = key
        self._client = _RequestsClient()


def _fetch_chargeback_report(server_url, source_api_key):
    from cometx.utils import admin_api_url, fetch_chargeback_report

    # Build the printed URL the same way fetch_chargeback_report builds the
    # one it requests (preserving any path prefix), so the debug line can't
    # drift from the URL actually hit. Printed with userinfo redacted: a base
    # like https://user:pass@host would otherwise put credentials on screen.
    url = admin_api_url(server_url, "/api/admin/chargeback/report")
    print(f"Fetching chargeback report from {redact_url_userinfo(url)}...")
    api = _ApiShim(server_url, source_api_key)
    return fetch_chargeback_report(api, host=server_url)


def _load_chargeback_report(path):
    print(f"Loading chargeback report from {path}...")
    with open(path, "r") as f:
        return json.load(f)


def _get_existing_workspaces(dest_url, headers):
    url = f"{dest_url}/api/rest/v2/workspaces"
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    # Handle {"workspaceNames": [...]} dict shape
    if isinstance(data, dict):
        names = data.get("workspaceNames", [])
        if names and isinstance(names[0], dict):
            return {ws["name"] for ws in names}
        return set(names)
    # Handle list of dicts with a "name" key
    if data and isinstance(data[0], dict):
        return {ws["name"] for ws in data}
    # Handle flat list of strings
    return set(data)


def _create_workspace(dest_url, headers, workspace_name):
    url = f"{dest_url}/api/rest/v2/write/workspace/new"
    resp = requests.post(
        url,
        headers=headers,
        json={"name": workspace_name},
        timeout=15,
    )
    resp.raise_for_status()


def _redact_error(value, api_key):
    """Hide the API key and URL credentials in a server's error body.

    A server or proxy may echo the request. Keeps the shape of a JSON body.
    """
    if isinstance(value, dict):
        return {key: _redact_error(item, api_key) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_error(item, api_key) for item in value]
    if not isinstance(value, str):
        return value
    # The part before "*" is the secret; the rest encodes the server URL
    for secret in (api_key, api_key.split("*", 1)[0]):
        if secret:
            value = value.replace(secret, "***")
    return redact_url_userinfo(value)


def _add_member(url, headers, email, workspace_name):
    """Attempt to add a single member. Returns (status, error_info_or_None)."""
    payload = {
        "userEmail": email,
        "workspaceName": workspace_name,
        "admin": True,
    }
    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=15,
        )

        if response.status_code == 200:
            return "added", None

        try:
            error_msg = response.json()
        except ValueError:
            error_msg = response.text

        is_already_member = isinstance(
            error_msg, dict
        ) and "already member of" in error_msg.get("msg", "")
        if is_already_member:
            return "already_member", None

        # Only the reason is printed: the body is the server's own text, and
        # goes to the failures file.
        return "failed", {
            "status": response.status_code,
            "reason": http.client.responses.get(response.status_code, "HTTP error"),
            "error": _redact_error(error_msg, headers.get("Authorization", "")),
        }

    except requests.exceptions.RequestException as e:
        # Only the exception type is printed: requests puts the request URL in
        # its messages, and that URL may carry credentials. The redacted message
        # goes to the failures file for troubleshooting.
        return "failed", {
            "status": "exception",
            "reason": type(e).__name__,
            "error": type(e).__name__,
            "detail": redact_url_userinfo(str(e)),
        }


def migrate_users(parsed_args):
    api_key = parsed_args.api_key or os.environ.get("COMET_API_KEY")
    if not api_key:
        print("[ERROR] No API key found. Set COMET_API_KEY or pass --api-key.")
        sys.exit(1)

    source_api_key = parsed_args.source_api_key
    create_workspaces = parsed_args.create_workspaces
    dry_run = parsed_args.dry_run
    failures_output = parsed_args.failures_output

    if not parsed_args.chargeback_report and not source_api_key:
        print(
            "[ERROR] --source-api-key is required when --chargeback-report is not provided."
        )
        sys.exit(1)

    dest_url = _resolve_server_url(api_key, parsed_args.url)
    # Redacted on the way out only -- dest_url itself keeps any userinfo so
    # requests to a deployment relying on it still authenticate.
    print(f"Destination URL: {redact_url_userinfo(dest_url)}")

    if parsed_args.chargeback_report:
        data = _load_chargeback_report(parsed_args.chargeback_report)
    else:
        source_url = _resolve_server_url(source_api_key, parsed_args.source_url)
        print(f"Source URL: {redact_url_userinfo(source_url)}")
        if source_url == dest_url and source_api_key == api_key:
            print(
                "[WARNING] Source and destination URL and API key are identical. "
                "Are you sure you want to migrate users to the same environment?"
            )
        try:
            data = _fetch_chargeback_report(source_url, source_api_key)
        except InvalidServerURLError as e:
            # admin_api_url() rejects a malformed base. source_url may come
            # from an API key's embedded baseUrl (see _resolve_server_url),
            # which isn't validated up front -- surface it as a clean CLI
            # error rather than letting it crash with a traceback. Matched on
            # its own type so a non-JSON 200 (json.JSONDecodeError, also a
            # ValueError) isn't misreported as a bad URL.
            print(f"[ERROR] Invalid source server URL: {redact_url_userinfo(str(e))}")
            sys.exit(1)
        except requests.exceptions.RequestException as e:
            print(
                f"[ERROR] Failed to fetch chargeback report: {redact_url_userinfo(str(e))}"
            )
            sys.exit(1)
        except ValueError as e:
            # json.JSONDecodeError from response.json(): the endpoint answered
            # 2xx with a non-JSON body, typically an SSO/reverse-proxy HTML
            # login page in front of the Comet server.
            print(
                "[ERROR] The chargeback endpoint did not return JSON "
                f"(is {redact_url_userinfo(source_url)} behind a login/proxy?): {redact_url_userinfo(str(e))}"
            )
            sys.exit(1)

    workspaces = data.get("workspaces", [])
    print(f"Found {len(workspaces)} workspaces\n")

    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
    }

    if create_workspaces and not dry_run:
        print("Checking existing workspaces on destination...")
        try:
            existing = _get_existing_workspaces(dest_url, headers)
        except requests.exceptions.RequestException as e:
            print(
                f"[ERROR] Failed to list destination workspaces: {redact_url_userinfo(str(e))}"
            )
            sys.exit(1)

        ws_created = 0
        for workspace in workspaces:
            ws_name = workspace["name"]
            if ws_name not in existing:
                try:
                    _create_workspace(dest_url, headers, ws_name)
                    print(f"  [CREATED] Workspace '{ws_name}'")
                    ws_created += 1
                except requests.exceptions.RequestException as e:
                    print(
                        f"  [ERROR] Failed to create workspace '{ws_name}': {redact_url_userinfo(str(e))}"
                    )
        print(f"Created {ws_created} new workspace(s)\n")
    elif create_workspaces and dry_run:
        print("[DRY RUN] Would check/create workspaces on destination\n")

    add_member_url = f"{dest_url}/api/rest/v2/write/add-workspace-member"

    total_added = 0
    total_skipped = 0
    total_no_email = 0
    total_already_member = 0
    total_failed = 0
    failures = []

    for workspace in workspaces:
        ws_name = workspace["name"]
        members = workspace.get("members", [])

        if not members:
            print(f"[SKIP] Workspace '{ws_name}' — no members, skipping")
            total_skipped += 1
            continue

        print(f"\n{'=' * 60}")
        print(f"Workspace: {ws_name} ({len(members)} members)")
        print(f"{'=' * 60}")

        ws_added = 0
        ws_no_email = 0
        ws_already_member = 0
        ws_failed = 0

        for member in members:
            email = member.get("email")

            if not email:
                ws_no_email += 1
                total_no_email += 1
                print(f"  [SKIP] '{member['userName']}' has no email, skipping")
                continue

            if dry_run:
                print(f"  [DRY RUN] Would add '{email}' to '{ws_name}'")
                ws_added += 1
                total_added += 1
                continue

            status, error_info = _add_member(add_member_url, headers, email, ws_name)

            if status == "added":
                ws_added += 1
                total_added += 1
            elif status == "already_member":
                ws_already_member += 1
                total_already_member += 1
            else:
                print(
                    f"  [FAIL] '{email}' -> '{ws_name}' "
                    f"— {error_info['status']}: {error_info['reason']}"
                )
                ws_failed += 1
                total_failed += 1
                failures.append(
                    {
                        "workspace": ws_name,
                        "email": email,
                        **error_info,
                    }
                )

        if dry_run:
            print(f"  [DRY RUN] Total: would add {ws_added}/{len(members)} users")
        else:
            parts = [f"  Added {ws_added}/{len(members)} users successfully"]
            if ws_already_member:
                parts.append(f"{ws_already_member} already a member")
            if ws_no_email:
                parts.append(f"{ws_no_email} skipped (no email)")
            if ws_failed:
                parts.append(f"{ws_failed} failed")
            print(
                parts[0] + (" (" + ", ".join(parts[1:]) + ")" if len(parts) > 1 else "")
            )

    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Workspaces processed : {len(workspaces)}")
    print(f"  Workspaces skipped   : {total_skipped} (no members)")
    print(f"  Users added          : {total_added}")
    print(f"  Already a member     : {total_already_member}")
    print(f"  Skipped (no email)   : {total_no_email}")
    print(f"  Failures             : {total_failed}")

    if dry_run:
        print("\n  *** DRY RUN MODE — no API calls were made ***")
        print("  *** Remove --dry-run to execute for real ***")

    if failures:
        with open(failures_output, "w") as f:
            json.dump(failures, f, indent=2)
        print(f"\n  Failed operations saved to {failures_output}")


def main(args):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    get_parser_arguments(parser)
    parsed_args = parser.parse_args(args)
    migrate_users(parsed_args)


if __name__ == "__main__":
    main(sys.argv[1:])
