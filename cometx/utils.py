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

import base64
import os
import re
import sys
import time
from datetime import datetime, timedelta
from urllib.parse import urlparse

import six
from comet_ml.config import get_config
from comet_ml.utils import clean_string, get_root_url


class ProgressBar:
    """
    A simple ASCII progress bar, showing a box for each item.
    Uses no control characters.
    """

    def __init__(self, sequence, description=None):
        """
        The sequence to iterate over. For best results,
        don't print during the iteration.
        """
        self.sequence = sequence
        if description:
            self.description = "%s " % description
        else:
            self.description = None

    def set_description(self, description):
        self.description = "%s " % description

    def __iter__(self):
        if self.description:
            print(self.description, end="")
        print("[", end="")
        sys.stdout.flush()
        for item in self.sequence:
            print("█", end="")
            sys.stdout.flush()
            yield item
        print("]")


def _input_user(prompt):
    # type: (str) -> str
    """Independent function to apply clean_string to all responses + make mocking easier"""
    return clean_string(six.moves.input(prompt))


def _input_user_yn(prompt):
    # type: (str) -> bool
    while True:
        response = _input_user(prompt).lower()
        if response.startswith("y") or response.startswith("n"):
            break
    return response.startswith("y")


def get_file_extension(file_path):
    if file_path is None:
        return ""

    ext = os.path.splitext(file_path)[1]
    if not ext:
        return ""

    # Get rid of the leading "."
    if "." in ext:
        return ext[1::]
    else:
        return ext


def display_invalid_api_key(*, cloud_url=None):
    # The key itself is never echoed, not even in part: it is a credential, and
    # the message is just as actionable without it.
    url = cloud_url or get_root_url(get_config("comet.url_override"))
    print(
        "Invalid Comet API key for %r. Check COMET_API_KEY or the comet.api_key "
        "setting in your Comet config." % redact_url_userinfo(url)
    )


def get_query_experiments(api, query_string, workspace, project_name):
    from datetime import datetime

    from comet_ml.query import Environment, Metadata, Metric, Other, Parameter, Tag

    env = {
        "Environment": Environment,
        "Metadata": Metadata,
        "Metric": Metric,
        "Other": Other,
        "Parameter": Parameter,
        "Tag": Tag,
        "datetime": datetime,
    }
    query = eval(query_string, env)
    return api.query(workspace, project_name, query)


def download_url(
    url, output_filename, width=None, height=None, timeout=5, headless=False
):
    """
    Args:
        url: (str) the URL to download
        output_filename: (str) should end in ".pdf" or ".html"
        width: (int or float) default None; if output_filename is a pdf, then
            units are in inches. Otherwise ignored
        height: (int or float) default None; if output_filename is a pdf, then
            units are in inches. Otherwise ignored
    """
    try:
        from selenium import webdriver
        from selenium.webdriver.common.print_page_options import PrintOptions
    except Exception:
        print("Downloading urls requires selenium; pip install selenium")
        return

    options = webdriver.ChromeOptions()
    if headless:
        options.add_argument("--headless")

    driver = webdriver.Chrome(options=options)
    driver.get(url)
    time.sleep(timeout)

    try:
        button = driver.find_element(
            by="xpath", value='//*[@id="onetrust-reject-all-handler"]'
        )
    except Exception:
        button = None

    if button:
        button.click()
        time.sleep(2)

    if output_filename.endswith(".html"):
        page_source = driver.page_source
        with open(output_filename, "w", encoding="utf-8") as fp:
            fp.write(page_source)

    elif output_filename.endswith(".pdf"):
        print_options = PrintOptions()
        # paper size should be in centimeters
        if width is not None:
            print_options.page_width = width * 2.54
        if height is not None:
            print_options.page_height = height * 2.54
        pdf = driver.print_page(print_options=print_options)
        pdf_bytes = base64.b64decode(pdf)
        with open(output_filename, "wb") as fp:
            fp.write(pdf_bytes)

    elif output_filename.endswith(".png"):
        driver.save_screenshot(output_filename)

    else:
        raise Exception("unknown output_filename type: should end with html or pdf")

    driver.quit()


def format_time_key(dt, unit):
    """
    Format a datetime object as a time key based on the specified unit.

    Args:
        dt: datetime object
        unit: One of "month", "week", "day", "hour"

    Returns:
        str: Formatted time key
    """
    if unit == "month":
        return dt.strftime("%Y-%m")
    elif unit == "week":
        # ISO week format: YYYY-WW
        year, week, _ = dt.isocalendar()
        return f"{year}-W{week:02d}"
    elif unit == "day":
        return dt.strftime("%Y-%m-%d")
    elif unit == "hour":
        return dt.strftime("%Y-%m-%d-%H")
    else:
        raise ValueError(f"Unknown unit: {unit}")


def parse_time_key(time_key, unit):
    """
    Parse a time key string back to a datetime object.

    Args:
        time_key: Time key string (e.g., "2024-01", "2024-W01", "2024-01-01", "2024-01-01-12")
        unit: One of "month", "week", "day", "hour"

    Returns:
        datetime: Parsed datetime object
    """
    if unit == "month":
        return datetime.strptime(time_key, "%Y-%m")
    elif unit == "week":
        # Parse ISO week format: YYYY-WW
        year_str, week_str = time_key.split("-W")
        year = int(year_str)
        week = int(week_str)
        # Create datetime for January 4th of the year (which is always in week 1)
        jan4 = datetime(year, 1, 4)
        # Get the Monday of week 1
        days_since_monday = jan4.weekday()
        week1_monday = jan4 - timedelta(days=days_since_monday)
        # Add weeks to get to the target week
        target_monday = week1_monday + timedelta(weeks=(week - 1))
        return target_monday
    elif unit == "day":
        return datetime.strptime(time_key, "%Y-%m-%d")
    elif unit == "hour":
        return datetime.strptime(time_key, "%Y-%m-%d-%H")
    else:
        raise ValueError(f"Unknown unit: {unit}")


def get_next_time_key(time_key, unit):
    """
    Get the next time key after the given one.

    Args:
        time_key: Current time key string
        unit: One of "month", "week", "day", "hour"

    Returns:
        str: Next time key
    """
    dt = parse_time_key(time_key, unit)
    if unit == "month":
        if dt.month == 12:
            next_dt = dt.replace(year=dt.year + 1, month=1)
        else:
            next_dt = dt.replace(month=dt.month + 1)
    elif unit == "week":
        next_dt = dt + timedelta(weeks=1)
    elif unit == "day":
        next_dt = dt + timedelta(days=1)
    elif unit == "hour":
        next_dt = dt + timedelta(hours=1)
    else:
        raise ValueError(f"Unknown unit: {unit}")
    return format_time_key(next_dt, unit)


def get_unit_label(unit):
    """
    Get a human-readable label for a time unit.

    Args:
        unit: One of "month", "week", "day", "hour"

    Returns:
        str: Label (e.g., "Month", "Week", "Day", "Hour")
    """
    labels = {
        "month": "Month",
        "week": "Week",
        "day": "Day",
        "hour": "Hour",
    }
    return labels.get(unit, unit.capitalize())


def get_unit_label_plural(unit):
    """
    Get a human-readable plural label for a time unit.

    Args:
        unit: One of "month", "week", "day", "hour"

    Returns:
        str: Plural label (e.g., "Months", "Weeks", "Days", "Hours")
    """
    labels = {
        "month": "Months",
        "week": "Weeks",
        "day": "Days",
        "hour": "Hours",
    }
    return labels.get(unit, unit.capitalize() + "s")


def resolve_workspace(workspace=None, api=None):
    """
    Return a workspace name, falling back to the account's default.

    Args:
        workspace: (str, optional) a workspace name; returned unchanged if given
        api: (API, optional) an API instance to reuse; one is created if omitted

    Returns: the given workspace, the configured default workspace, or -- if
        neither is set and the account has exactly one workspace -- that one.

    Raises:
        ValueError: if no workspace was given, no default is configured, and the
            account has several workspaces to choose between.
    """
    if workspace:
        return workspace

    if api is None:
        from .api import API

        api = API()

    configured = api.get_default_workspace()
    if configured:
        return configured

    workspaces = api.get_workspaces()
    if len(workspaces) == 1:
        return workspaces[0]

    raise ValueError(
        "Unable to pick a workspace: several are available -- %s"
        % ", ".join(sorted(workspaces))
    )


def get_project_url(workspace, project_name, api=None):
    """
    Return the URL of a project in the Comet UI.

    Args:
        workspace: (str) the workspace name
        project_name: (str) the project name
        api: (API, optional) an API instance to reuse; one is created if omitted

    Returns: the project's URL, on whichever server the API is configured for.
    """
    if api is None:
        from .api import API

        api = API()

    return "%s/%s/%s" % (api.server_url.rstrip("/"), workspace, project_name)


def get_first_experiment(api, workspace, project_name):
    """
    Return one APIExperiment from a project, for code that just needs an example.

    Args:
        api: (API) an API instance
        workspace: (str) the workspace name
        project_name: (str) the project name

    Returns: the project's first APIExperiment, or None if the project is empty.
    """
    experiments = api.get_experiments(workspace, project_name)
    return experiments[0] if experiments else None


def remove_extra_slashes(path):
    if path:
        if path.startswith("/"):
            path = path[1:]
        if path.endswith("/"):
            path = path[:-1]
        return path
    else:
        return ""


# The one place the accepted-scheme rule is written down.
ALLOWED_SERVER_SCHEMES = ("http", "https")

# `scheme://userinfo@` anywhere in the value -- unanchored so a URL quoted in
# the middle of an exception message is caught too. The userinfo class excludes
# `/?#` and whitespace so an `@` later in a path, query, or sentence can't be
# mistaken for credentials. It runs to the last `@` before the host, as urllib
# splits userinfo, so a password containing `@` is hidden in full.
_SCHEME_USERINFO_RE = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)(?P<info>[^/?#\s]+)@"
)
# A scheme-less base (`user:pass@host`), only at the very start of the value.
_BARE_USERINFO_RE = re.compile(r"^[^/?#\s]+@")


def exception_text(exc):
    """Render `exc` as a printable string, tolerating a broken `__str__`.

    `comet_ml.exceptions.NotFound.__str__` returns `None` when the 404 body is
    not JSON (an HTML error page from a proxy/ingress, say), and
    `CometRestApiException` siblings can do the same. A bare `str(exc)` then
    raises `TypeError: __str__ returned non-string`.

    That is dangerous inside an `except` block: the new exception aborts the
    handler, so any `sys.exit(1)` after the print never runs and the real
    error is replaced by a traceback from the error handling itself. Every
    caller that renders an exception for the operator must go through here.

    Falls back to the exception's class name, plus its response status code
    when there is one, so the operator still learns what happened.
    """
    try:
        text = str(exc)
    except Exception:
        text = None
    if text:
        return text
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return "%s (HTTP %s)" % (type(exc).__name__, status)
    return type(exc).__name__


def http_error_status(exc):
    """HTTP status of a failed request, or `None`.

    Taken only from a real response, never parsed out of the exception's text.
    Callers route on this -- 401/403 means the key was refused, 404 means MPM
    is not installed or not routed -- so a status guessed from incidental text
    does not degrade to "unknown", it asserts something specific and wrong,
    and that answer is then recorded and rendered.

    There is nothing to lose by refusing to guess: every HTTP failure the SDK
    raises carries a response. `CometRestApiException.__init__` always assigns
    one, and `NotFound` and `Unauthorized` both subclass it. So the text branch
    could only ever fire for a *non*-HTTP exception -- a connection reset, a
    DNS failure, a parse error -- where any `status_code: NNN` in the message
    is by definition incidental to some inner frame. It had no upside and one
    failure mode.

    `apparent_http_status` below is the permissive counterpart, for callers
    that only shape a message someone reads.
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    return None


def apparent_http_status(exc):
    """HTTP status of a failed request, falling back to `status_code: NNN` in
    the exception's text.

    For callers that only choose the wording of a message a human reads --
    "this needs an admin key" against "that URL is wrong". Guessing is
    acceptable there because the reader sees the underlying error alongside
    it, and a wrong guess costs a confusing sentence.

    Use `http_error_status` instead whenever the answer is recorded, rendered
    as data, or routed on. The distinction is the whole point of having two:
    an unknown status that merely reads as unknown is harmless, while one that
    becomes `not_found` in a stored result asserts that MPM is not installed.
    """
    status = http_error_status(exc)
    if status is not None:
        return status
    match = re.search(r"status_code:\s*(\d+)", exception_text(exc))
    return int(match.group(1)) if match else None


def redact_url_userinfo(value):
    """Replace any `user:password@` userinfo in `value` with `***@`.

    Operators can legitimately point these admin commands at a base URL
    carrying credentials (`https://user:pass@comet.internal`). Those must never
    reach the terminal or a log, so run every URL through this before printing
    it or embedding it in an error message. Accepts free text as well as a bare
    URL, since SDK/HTTP exceptions routinely quote the request URL. Anything
    but None is converted to a string, so an exception is redacted too.

    The URL actually requested is left intact -- stripping userinfo there would
    break a deployment relying on it for proxy/basic auth, and the credentials
    are bound for that host either way.
    """
    if value is None:
        return None
    return _BARE_USERINFO_RE.sub(
        "***@", _SCHEME_USERINFO_RE.sub(r"\g<scheme>***@", str(value))
    )


class InvalidServerURLError(ValueError):
    """Raised when an operator-supplied Comet server URL is malformed.

    A distinct type (rather than a bare `ValueError`) so callers can tell a
    URL/config problem apart from the other `ValueError` subclasses that can
    surface from the same call site -- notably `json.JSONDecodeError`, which
    `response.json()` raises when a server answers 2xx with a non-JSON body
    (an SSO/reverse-proxy HTML login page). Subclasses `ValueError` so
    existing `except ValueError` callers keep working.
    """


def validate_server_base(url, label="Comet server URL"):
    """Validate an operator-supplied server base and return its parse result.

    The single shared rule behind `admin_api_url`, migrate-users'
    `--url`/`--source-url`, and its request boundary, so those three can't
    drift into accepting different bases. Accepts http(s) with a host and
    rejects only clearly-malformed values (no scheme, non-http(s) scheme, or
    empty host). `label` names the offending input in the error message, whose
    echo of the value is passed through `redact_url_userinfo` so a base carrying
    credentials can't leak them into the terminal or a log.

    This is a boundary sanity check, NOT an SSRF control: it intentionally does
    not denylist private/loopback hosts, since operators legitimately point
    these admin commands at internal addresses. On-prem Comet servers are
    reached over plain http, which is why https is not required.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ALLOWED_SERVER_SCHEMES or not parsed.netloc:
        raise InvalidServerURLError(
            "%s must be an http(s):// URL with a host; got %r."
            % (label, redact_url_userinfo(url))
        )
    return parsed


def admin_api_url(base, path):
    """Join an operator-supplied server base with an admin API `path`.

    Validates `base` via the shared `validate_server_base`, then preserves its
    scheme, host, and any path prefix a deployment sits behind (e.g.
    `/comet`).

    A trailing `/clientlib` segment is dropped: it is the SDK's own API root
    (the SDK's `comet.url_override` ends in `/clientlib/`), and the admin and
    MPM APIs are served beside it, not under it. Joined naively,
    `https://host/clientlib/` gave `https://host/clientlib/api/admin/...`,
    which 404s. `smoke_test` strips it the same way.
    """
    parsed = validate_server_base(base)
    prefix = parsed.path.rstrip("/")
    if prefix == "/clientlib" or prefix.endswith("/clientlib"):
        prefix = prefix[: -len("/clientlib")]
    return "%s://%s%s%s" % (parsed.scheme, parsed.netloc, prefix, path)


def fetch_chargeback_report(api, host=None, report_month=None, anonymize=False):
    """Fetch the admin chargeback report JSON.

    Single source for the `/api/admin/chargeback/report` call used by the
    chargeback-report action, migrate-users, and growth-report. `host`
    overrides the base URL derived from `api.config["comet.url_override"]`;
    `report_month` (YYYY-MM) adds `?reportMonth=`; `anonymize` adds
    `?anonymize=true`, which servers that support it answer with usernames
    replaced by pseudonyms and emails left out (and `"anonymized": true` in the
    body). The base's path prefix (if any) is preserved -- see `admin_api_url`.
    """
    if host is not None:
        base = host
    else:
        base = api.config["comet.url_override"]
    url = admin_api_url(base, "/api/admin/chargeback/report")
    # Pass reportMonth as a query param so it's URL-encoded rather than
    # interpolated raw into the URL.
    params = {"reportMonth": report_month} if report_month else {}
    if anonymize:
        params["anonymize"] = "true"
    response = api._client.get(
        url, headers={"Authorization": api.api_key}, params=params
    )
    return response.json()
