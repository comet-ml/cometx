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
#  Copyright (c) 2024 Cometx Development
#      Team. All rights reserved.
# ****************************************
"""
Perform admin functions for Comet.

Commands:
    chargeback-report
        Generate a chargeback report from the Comet server.

        Usage:
            cometx admin chargeback-report [YEAR-MONTH] [--anonymize]

        Arguments:
            YEAR-MONTH (optional, deprecated)
                The YEAR-MONTH to run report for, eg 2024-09.
                If not provided, generates a report for all available periods.

        Options:
            --anonymize
                Replace usernames with pseudonyms and leave out emails. Counts
                and service-account names are kept. Requires a server that
                supports it; otherwise nothing is saved.

        Output:
            Saves a JSON file: comet-chargeback-report.json (or comet-chargeback-report-{YEAR-MONTH}.json),
            with an "-anonymized" suffix under --anonymize

    usage-report
        Generate a usage report with experiment counts and statistics for one or more workspaces/projects.

        Usage:
            cometx admin usage-report WORKSPACE [WORKSPACE ...]
            cometx admin usage-report WORKSPACE/PROJECT [WORKSPACE/PROJECT ...]

        Arguments:
            WORKSPACE_PROJECT (required, one or more)
                One or more WORKSPACE or WORKSPACE/PROJECT to run usage report for.
                If WORKSPACE is provided without a project, all projects in that workspace will be included.

        Options:
            --units {month,week,day,hour}
                Time unit for grouping experiments (default: month)
                - month: Group by month (YYYY-MM format)
                - week: Group by ISO week (YYYY-WW format)
                - day: Group by day (YYYY-MM-DD format)
                - hour: Group by hour (YYYY-MM-DD-HH format)

            --max-experiments-per-chart N
                Maximum number of workspaces/projects per chart (default: 100).
                If more workspaces/projects are provided, multiple charts will be generated.

            --no-open
                Don't automatically open the generated PDF file after generation.

        Output:
            Generates a PDF report containing:
            - Summary statistics (total experiments, users, run times, GPU utilization)
            - Experiment count charts by time unit
            - GPU utilization charts (if GPU data is available)
            - GPU memory utilization charts (if GPU data is available)

    gpu-report
        Generate a GPU usage report for one or more workspaces/projects.

        Usage:
            cometx admin gpu-report WORKSPACE [WORKSPACE ...] --start-date DATE
            cometx admin gpu-report WORKSPACE/PROJECT [WORKSPACE/PROJECT ...] --start-date DATE

        Arguments:
            WORKSPACE_PROJECT (required, one or more)
                One or more WORKSPACE or WORKSPACE/PROJECT to run GPU report for.
                If WORKSPACE is provided without a project, all projects in that workspace will be included.

        Options:
            --start-date DATE
                Start date for the report in YYYY-MM-DD format (required).

            --end-date DATE
                End date for the report in YYYY-MM-DD format (optional).
                If not provided, reports from start-date onwards.

            --metrics METRIC [METRIC ...]
                List of metrics to track (optional).
                If not provided, uses default GPU metrics.

        Output:
            Returns a dictionary of metrics keyed by experiment key.

    optimizer-report
        Generate a report for an optimizer instance.

        Usage:
            cometx admin optimizer-report OPTIMIZER_ID
            cometx admin optimizer-report OPTIMIZER_ID --app

        Arguments:
            OPTIMIZER_ID (required)
                The optimizer instance ID to generate a report for.

        Options:
            --app
                Launch interactive Streamlit web app instead of generating JSON file.

        Output:
            Without --app:
                Generates a JSON file containing all dashboard/data items:
                - optimizer-report-{OPTIMIZER_ID}.json

            With --app:
                Launches an interactive web interface where you can:
                - View optimizer dashboard with statistics
                - Filter by status
                - Navigate through paginated job assignments
                - View summary statistics

Global Options (available for all commands):
    --api-key KEY
        Set the COMET_API_KEY for authentication.

    --url-override URL
        Set the COMET_URL_OVERRIDE for custom Comet server.

    --host URL
        Override the HOST URL.

    --debug
        Enable debug output for troubleshooting.

Examples:
    cometx admin chargeback-report
    cometx admin chargeback-report 2024-09
    cometx admin usage-report my-workspace
    cometx admin usage-report my-workspace/project1 my-workspace/project2
    cometx admin usage-report workspace1 workspace2 --units week
    cometx admin usage-report workspace --units day --no-open
    cometx admin gpu-report my-workspace --start-date 2024-01-01
    cometx admin gpu-report my-workspace --start-date 2024-01-01 --end-date 2024-12-31
    cometx admin gpu-report workspace1/project1 workspace2 --start-date 2024-01-01 --metrics sys.gpu.0.gpu_utilization
    cometx admin optimizer-report abc123def456
    cometx admin optimizer-report abc123def456 --app

"""

import argparse
import json
import os
import sys

from comet_ml import API

from cometx.utils import exception_text, fetch_chargeback_report

from .admin_gpu_report import main as gpu_report_main
from .admin_growth_report import GrowthReportError, generate_growth_report
from .admin_optimizer_report import generate_json_report
from .admin_usage_report import generate_usage_report

ADDITIONAL_ARGS = False


# Local alias for the shared renderer. Lives in `cometx.utils` so
# `admin_growth_report._short_api_error` can use the same tolerant rendering
# without importing this module (admin.py imports FROM that module).
_exception_text = exception_text


def add_global_arguments(parser):
    """Add global arguments that are available for all commands."""
    parser.add_argument("--api-key", help="Set the COMET_API_KEY", type=str)
    parser.add_argument("--url-override", help="Set the COMET_URL_OVERRIDE", type=str)


def get_parser_arguments(parser):
    # Add global arguments to the main admin parser so they can appear anywhere in the command line
    # (e.g., "cometx admin --api-key KEY usage-report" or "cometx admin usage-report --api-key KEY")
    # The top-level parser will consume them first, but having them here ensures they're accepted
    # and shown in help if they appear after "admin"
    add_global_arguments(parser)

    # Add common arguments that apply to all admin subcommands
    parser.add_argument(
        "--host",
        help="Override the HOST URL",
        type=str,
    )
    parser.add_argument(
        "--debug", help="If given, allow debugging", default=False, action="store_true"
    )

    # Create subparsers for different admin actions
    subparsers = parser.add_subparsers(
        dest="ACTION",
        help="The admin action to perform",
        required=True,
    )

    # chargeback-report subcommand
    chargeback_description = """Generate a chargeback report from the Comet server.

Arguments:
    YEAR-MONTH (optional, deprecated)
        The YEAR-MONTH to run report for, eg 2024-09.
        If not provided, generates a report for all available periods.

Options:
    --anonymize
        Replace usernames with pseudonyms and leave out emails. Counts and
        service-account names are kept. Requires a server that supports it;
        otherwise nothing is saved.

Output:
    Saves a JSON file: comet-chargeback-report.json (or comet-chargeback-report-{YEAR-MONTH}.json),
    with an "-anonymized" suffix under --anonymize

Examples:
    cometx admin chargeback-report
    cometx admin chargeback-report 2024-09
    cometx admin chargeback-report --anonymize
"""
    chargeback_parser = subparsers.add_parser(
        "chargeback-report",
        help="Generate a chargeback report",
        description=chargeback_description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Add global arguments to subparser so they show in help
    add_global_arguments(chargeback_parser)
    chargeback_parser.add_argument(
        "YEAR_MONTH",
        nargs="?",
        help="(deprecated) The YEAR-MONTH to run report for, eg 2024-09",
        metavar="YEAR-MONTH",
        type=str,
        default=None,
    )
    chargeback_parser.add_argument(
        "--anonymize",
        action="store_true",
        default=False,
        help=(
            "Replace usernames with pseudonyms and leave out emails; counts and "
            "service-account names are kept"
        ),
    )

    # usage-report subcommand
    usage_report_description = """Generate a usage report with experiment counts and statistics for one or more workspaces/projects.

Arguments:
    WORKSPACE_PROJECT (optional, one or more)
        One or more WORKSPACE or WORKSPACE/PROJECT to run usage report for.
        If WORKSPACE is provided without a project, all projects in that workspace will be included.
        Not needed when using --app flag.

Options:
    --app
        Launch interactive Streamlit web app instead of generating PDF.

Output:
    Generates a PDF report containing:
    - Summary statistics (total experiments, users, run times, GPU utilization)
    - Experiment count charts by time unit
    - GPU utilization charts (if GPU data is available)
    - GPU memory utilization charts (if GPU data is available)

    With --app, launches an interactive web interface where you can:
    - Select workspace and project from dropdowns
    - View statistics and charts interactively
    - Change time units and regenerate reports

Examples:
    cometx admin usage-report my-workspace
    cometx admin usage-report my-workspace/project1 my-workspace/project2
    cometx admin usage-report workspace1 workspace2 --units week
    cometx admin usage-report workspace --units day --no-open
    cometx admin usage-report --app
"""
    usage_parser = subparsers.add_parser(
        "usage-report",
        help="Generate a usage report for one or more workspaces/projects",
        description=usage_report_description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Add global arguments to subparser so they show in help
    add_global_arguments(usage_parser)
    usage_parser.add_argument(
        "WORKSPACE_PROJECT",
        nargs="*",
        help="One or more WORKSPACE or WORKSPACE/PROJECT to run usage report for (not needed with --app)",
        metavar="WORKSPACE",
        type=str,
    )
    usage_parser.add_argument(
        "--app",
        help="Launch interactive Streamlit web app instead of generating PDF",
        default=False,
        action="store_true",
    )
    usage_parser.add_argument(
        "--no-open",
        help="Don't automatically open the generated PDF file",
        default=False,
        action="store_true",
    )
    usage_parser.add_argument(
        "--max-experiments-per-chart",
        help="Maximum number of workspaces/projects per chart (default: 100). If more are provided, multiple charts will be generated.",
        type=int,
        default=None,
        metavar="N",
    )
    usage_parser.add_argument(
        "--units",
        help="Time unit for grouping experiments (default: month)",
        choices=["month", "week", "day", "hour"],
        default="month",
        type=str,
    )

    # gpu-report subcommand
    gpu_report_description = """Generate a GPU usage report for one or more workspaces/projects.

Arguments:
    WORKSPACE_PROJECT (required, one or more)
        One or more WORKSPACE or WORKSPACE/PROJECT to run GPU report for.
        If WORKSPACE is provided without a project, all projects in that workspace will be included.

Options:
    --start-date DATE
        Start date for the report in YYYY-MM-DD format (optional, collects all data if not provided).

    --end-date DATE
        End date for the report in YYYY-MM-DD format (optional).
        If not provided, reports from start-date onwards.

    --metrics METRIC [METRIC ...]
        List of metrics to track (optional).
        If not provided, uses default GPU metrics:
        - sys.gpu.0.gpu_utilization
        - sys.gpu.0.memory_utilization
        - sys.gpu.0.used_memory
        - sys.gpu.0.power_usage
        - sys.gpu.0.temperature

    --aggregate-metric {max,avg}
        Aggregation method for time series charts (default: avg).
        - max: Use maximum value per time period
        - avg: Use average value per time period

    --open
        Automatically open the generated PDF file after generation.

    --app
        Launch interactive Streamlit web app instead of generating PDF.
        The JSON file will be generated first and automatically loaded in the app.
        The app allows you to interactively change aggregation (workspace, project, user),
        time units (year, month, week, day), and date ranges.

Output:
    Without --app:
        Generates a PDF report and JSON file containing:
        - Summary statistics (total experiments, workspaces, metrics tracked)
        - Average metrics by workspace charts
        - Maximum metrics by month charts
        - JSON file: gpu_report_{workspace_projects}.json

    With --app:
        Launches an interactive web interface where you can:
        - Change aggregation (workspace, project, user)
        - Change time units (year, month, week, day)
        - Select start and end dates from the data
        - View charts for each metric

Examples:
    cometx admin gpu-report my-workspace
    cometx admin gpu-report my-workspace --start-date 2024-01-01
    cometx admin gpu-report my-workspace --start-date 2024-01-01 --end-date 2024-12-31
    cometx admin gpu-report workspace1/project1 workspace2
    cometx admin gpu-report my-workspace --metrics sys.gpu.0.gpu_utilization sys.gpu.0.memory_utilization
    cometx admin gpu-report my-workspace --open
    cometx admin gpu-report my-workspace --app
"""
    gpu_parser = subparsers.add_parser(
        "gpu-report",
        help="Generate a GPU usage report for one or more workspaces/projects",
        description=gpu_report_description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Add global arguments to subparser so they show in help
    add_global_arguments(gpu_parser)
    gpu_parser.add_argument(
        "WORKSPACE_PROJECT",
        nargs="*",
        help="One or more WORKSPACE or WORKSPACE/PROJECT to run GPU report for",
        metavar="WORKSPACE",
        type=str,
    )
    gpu_parser.add_argument(
        "--start-date",
        help="Start date for the report in YYYY-MM-DD format (optional, collects all data if not provided)",
        type=str,
        required=False,
    )
    gpu_parser.add_argument(
        "--end-date",
        help="End date for the report in YYYY-MM-DD format (optional)",
        type=str,
        default=None,
    )
    gpu_parser.add_argument(
        "--metrics",
        help="List of metrics to track (optional, uses defaults if not provided)",
        nargs="+",
        type=str,
        default=None,
    )
    gpu_parser.add_argument(
        "--aggregate-metric",
        help="Aggregation method for time series charts (default: avg)",
        choices=["max", "avg"],
        default="avg",
        type=str,
    )
    gpu_parser.add_argument(
        "--open",
        help="Automatically open the generated PDF file after generation",
        default=False,
        action="store_true",
    )
    gpu_parser.add_argument(
        "--app",
        help="Launch interactive Streamlit web app instead of generating PDF",
        default=False,
        action="store_true",
    )

    # optimizer-report subcommand
    optimizer_report_description = """Generate a report for an optimizer instance.

Arguments:
    OPTIMIZER_ID (required)
        The optimizer instance ID to generate a report for.

Options:
    --app
        Launch interactive Streamlit web app instead of generating JSON file.

Output:
    Without --app:
        Generates a JSON file containing all dashboard/data items:
        - optimizer-report-{OPTIMIZER_ID}.json

    With --app:
        Launches an interactive web interface where you can:
        - View optimizer dashboard with statistics
        - Filter by status
        - Navigate through paginated job assignments
        - View summary statistics

Examples:
    cometx admin optimizer-report abc123def456
    cometx admin optimizer-report abc123def456 --app
"""
    optimizer_parser = subparsers.add_parser(
        "optimizer-report",
        help="Generate a report for an optimizer instance",
        description=optimizer_report_description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Add global arguments to subparser so they show in help
    add_global_arguments(optimizer_parser)
    optimizer_parser.add_argument(
        "OPTIMIZER_ID",
        help="The optimizer instance ID to generate a report for",
        metavar="OPTIMIZER_ID",
        type=str,
    )
    optimizer_parser.add_argument(
        "--app",
        help="Launch interactive Streamlit web app instead of generating JSON file",
        default=False,
        action="store_true",
    )

    # growth-report subcommand
    growth_report_description = """\
Generate an org-wide people/usage growth report from the admin \
chargeback report.

Arguments:
    WORKSPACE (optional, one or more)
        One or more workspaces to run the growth report for.
        If not provided, all workspaces are included.

Requires an admin user's API key: the report is built entirely from the admin
chargeback report, which accepts only server admins and, on self-hosted
installs, organization admins. Workspace roles such as Manage don't count.
Without admin access the command exits with an error.

Output:
    Generates a self-contained HTML page with the organization overview, users,
    personal-vs-service, and leaderboard sections, all derived from the admin
    chargeback report and broken down by workspace/department.
    With --csv-dir, also writes Glue-ready CSV fact tables (growth_users.csv,
    growth_workspaces.csv, growth_org_kpis.csv); add --no-html for CSV-only
    output. With --mpm, adds MPM presence (monitored models per workspace).

Examples:
    cometx admin growth-report
    cometx admin growth-report my-workspace
    cometx admin growth-report workspace1 workspace2 --units week
    cometx admin growth-report my-workspace --window 30d
    cometx admin growth-report my-workspace --output report.html --no-open
    cometx admin growth-report --csv-dir ./out
    cometx admin growth-report --csv-dir ./out --no-html
    cometx admin growth-report --chargeback-report report.json --csv-dir ./out
    cometx admin growth-report --mpm --csv-dir ./out
"""
    growth_parser = subparsers.add_parser(
        "growth-report",
        help=(
            "Generate an org-wide people/usage growth report from the "
            "admin chargeback report"
        ),
        description=growth_report_description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Add global arguments to subparser so they show in help
    add_global_arguments(growth_parser)
    growth_parser.add_argument(
        "WORKSPACE",
        nargs="*",
        help="One or more workspaces to run the growth report for (empty = all)",
        metavar="WORKSPACE",
        type=str,
    )
    growth_parser.add_argument(
        "--units",
        help="Time unit for chart bucket granularity (default: month)",
        choices=["month", "week", "day", "hour"],
        default="month",
        type=str,
    )
    growth_parser.add_argument(
        "--window",
        help="Relative analysis window for KPIs, e.g. 7d/14d/30d/90d (default: 7d)",
        default="7d",
        type=str,
    )
    growth_parser.add_argument(
        "--output",
        help="Output HTML file path (default: growth_report.html)",
        default="growth_report.html",
        type=str,
    )
    growth_parser.add_argument(
        "--active-window",
        default="60d",
        help="Activity window for the users/people layer, e.g. 30d/60d (default: 60d)",
    )
    growth_parser.add_argument(
        "--leaderboard-top-n",
        type=int,
        default=5,
        help="Top/bottom N size for leaderboards (default: 5)",
    )
    growth_parser.add_argument(
        "--exclude-personal",
        action="store_true",
        default=False,
        help=(
            "Drop workspaces whose name matches --personal-pattern before "
            "collection (default: off; has no effect without --personal-pattern)"
        ),
    )
    growth_parser.add_argument(
        "--personal-pattern",
        default=None,
        help=(
            "Regex used with --exclude-personal to identify personal-workspace "
            "names to drop, e.g. '^user-' (default: none)"
        ),
    )
    growth_parser.add_argument(
        "--no-open",
        help="Don't automatically open the generated HTML file",
        default=False,
        action="store_true",
    )
    growth_parser.add_argument(
        "--csv-dir",
        default=None,
        help=(
            "Also write Glue-ready CSV fact tables (growth_users.csv, "
            "growth_workspaces.csv, growth_org_kpis.csv) into this directory"
        ),
        type=str,
    )
    growth_parser.add_argument(
        "--no-html",
        help="Skip the HTML report (use with --csv-dir for CSV-only output)",
        default=False,
        action="store_true",
    )
    growth_parser.add_argument(
        "--mpm",
        default=False,
        action="store_true",
        help=(
            "Include MPM presence (monitored models per workspace), collected "
            "from the MPM and model-registry APIs. The key's user must be an "
            "organization admin (or a member of every workspace); otherwise "
            "private models in other workspaces are silently missed. Makes one "
            "request per registry model in workspaces the user is not a member of"
        ),
    )
    growth_parser.add_argument(
        "--chargeback-report",
        default=None,
        help=(
            "Read the chargeback report from a local JSON file instead of "
            "calling the admin API (as saved by `cometx admin "
            "chargeback-report`)"
        ),
        type=str,
    )


def admin(parsed_args, remaining=None):
    # Called via `cometx admin ...`
    try:
        api = API()

        if parsed_args.ACTION == "chargeback-report":
            print("Attempting to get chargeback report...")
            anonymize = getattr(parsed_args, "anonymize", False)
            report = fetch_chargeback_report(
                api,
                host=parsed_args.host,
                report_month=parsed_args.YEAR_MONTH,
                anonymize=anonymize,
            )
            # A server without anonymization ignores the parameter and returns
            # the full report, usernames and emails included. Saving that under
            # an "anonymized" name would hand out exactly what was meant to be
            # withheld, so nothing is written.
            if anonymize and not (
                isinstance(report, dict) and report.get("anonymized") is True
            ):
                print(
                    "ERROR: this Comet server does not support anonymized "
                    "chargeback reports; nothing was saved. Upgrade the server, "
                    "or run without --anonymize."
                )
                sys.exit(1)
            filename = "comet-chargeback-report"
            if parsed_args.YEAR_MONTH:
                filename += "-%s" % parsed_args.YEAR_MONTH
            if anonymize:
                filename += "-anonymized"
            filename += ".json"
            print("Attempting to save chargeback report...")
            with open(filename, "w") as fp:
                fp.write(json.dumps(report))
            print("Chargeback report is saved in %r" % filename)
        elif parsed_args.ACTION == "usage-report":
            if parsed_args.app:
                # Launch Streamlit app

                # Set environment variables if --api-key or --url-override were provided
                if parsed_args.api_key:
                    os.environ["COMET_API_KEY"] = parsed_args.api_key
                if parsed_args.url_override:
                    os.environ["COMET_URL_OVERRIDE"] = parsed_args.url_override

                # Run the Streamlit app using streamlit's CLI
                try:
                    import streamlit.web.cli as stcli

                    # Get the path to admin_app.py
                    admin_app_path = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)), "admin_app.py"
                    )

                    # Launch streamlit with the app
                    sys.argv = ["streamlit", "run", admin_app_path]
                    stcli.main()
                except Exception as e:
                    print("ERROR launching Streamlit app: " + _exception_text(e))
                    if parsed_args.debug:
                        raise
                    sys.exit(1)
            else:
                # Generate PDF report
                workspace_projects = parsed_args.WORKSPACE_PROJECT

                if not workspace_projects:
                    print(
                        "ERROR: At least one workspace/project is required when not using --app"
                    )
                    sys.exit(1)

                try:
                    generate_usage_report(
                        api,
                        workspace_projects,
                        no_open=parsed_args.no_open,
                        max_datasets_per_chart=parsed_args.max_experiments_per_chart,
                        units=parsed_args.units,
                        debug=parsed_args.debug,
                    )
                except Exception as e:
                    print("ERROR: " + _exception_text(e))
                    sys.exit(1)
        elif parsed_args.ACTION == "gpu-report":
            workspace_projects = parsed_args.WORKSPACE_PROJECT or []
            start_date = parsed_args.start_date
            end_date = parsed_args.end_date
            metrics = parsed_args.metrics
            aggregate_metric = parsed_args.aggregate_metric

            if parsed_args.app:
                # Require workspace_projects for --app
                if not workspace_projects:
                    print(
                        "ERROR: At least one workspace/project is required when using --app"
                    )
                    sys.exit(1)

                # Generate JSON first
                json_file_path = None
                try:
                    print("Generating GPU report data...")
                    result = gpu_report_main(
                        workspace_projects=workspace_projects,
                        start_date=start_date,
                        end_date=end_date,
                        metrics=metrics,
                        max_workers=None,  # Use default
                        aggregate_metric=aggregate_metric,
                    )
                    if result:
                        json_file_path = result.get("json_file")
                        if json_file_path:
                            print(f"JSON report saved: {json_file_path}")
                        else:
                            print("ERROR: JSON file was not created")
                            sys.exit(1)
                    else:
                        print("ERROR: Failed to generate GPU report data")
                        sys.exit(1)
                except Exception as e:
                    print("ERROR: Could not generate JSON file: " + _exception_text(e))
                    if parsed_args.debug:
                        import traceback

                        traceback.print_exc()
                    sys.exit(1)

                # Launch Streamlit app
                # Set environment variables if --api-key or --url-override were provided
                if parsed_args.api_key:
                    os.environ["COMET_API_KEY"] = parsed_args.api_key
                if parsed_args.url_override:
                    os.environ["COMET_URL_OVERRIDE"] = parsed_args.url_override

                # Run the Streamlit app using streamlit's CLI
                try:
                    import tempfile

                    import streamlit.web.cli as stcli

                    # Get the path to admin_gpu_app.py
                    gpu_app_path = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)), "admin_gpu_app.py"
                    )

                    # Write JSON file path to a temp file
                    # The Streamlit app will read this file
                    temp_dir = tempfile.gettempdir()
                    json_path_file = os.path.join(
                        temp_dir, "comet_gpu_report_json_path.txt"
                    )
                    with open(json_path_file, "w") as f:
                        f.write(os.path.abspath(json_file_path))

                    # Launch streamlit with the app
                    sys.argv = ["streamlit", "run", gpu_app_path]
                    stcli.main()
                except Exception as e:
                    print("ERROR launching Streamlit app: " + _exception_text(e))
                    if parsed_args.debug:
                        raise
                    sys.exit(1)
            else:
                # Generate report (JSON is always saved by gpu_report_main)
                if not workspace_projects:
                    print(
                        "ERROR: At least one workspace/project is required when not using --app"
                    )
                    sys.exit(1)
                try:
                    result = gpu_report_main(
                        workspace_projects=workspace_projects,
                        start_date=start_date,
                        end_date=end_date,
                        metrics=metrics,
                        max_workers=None,  # Use default
                        aggregate_metric=aggregate_metric,
                    )
                    if result:
                        num_experiments = len(result.get("metrics", {}))
                        num_charts = len(result.get("charts", []))
                        pdf_file = result.get("pdf_file")
                        json_file = result.get("json_file")

                        print(
                            f"\nGPU report completed. Processed {num_experiments} experiments."
                        )
                        if num_charts > 0:
                            print(f"Generated {num_charts} charts:")
                            for chart_file in result.get("charts", []):
                                print(f"  - {chart_file}")
                        if json_file:
                            print(f"JSON report: {json_file}")
                        if pdf_file:
                            print(f"PDF report: {pdf_file}")
                            # Open PDF if --open flag is set
                            if parsed_args.open:
                                from .admin_gpu_report import open_pdf

                                open_pdf(pdf_file, debug=parsed_args.debug)
                except Exception as e:
                    print("ERROR: " + _exception_text(e))
                    if parsed_args.debug:
                        import traceback

                        traceback.print_exc()
                    sys.exit(1)
        elif parsed_args.ACTION == "optimizer-report":
            optimizer_id = parsed_args.OPTIMIZER_ID

            if parsed_args.app:
                # Launch Streamlit app
                # Set environment variables if --api-key or --url-override were provided
                if parsed_args.api_key:
                    os.environ["COMET_API_KEY"] = parsed_args.api_key
                if parsed_args.url_override:
                    os.environ["COMET_URL_OVERRIDE"] = parsed_args.url_override

                # Run the Streamlit app using streamlit's CLI
                try:
                    import streamlit.web.cli as stcli

                    # Get the path to admin_optimizer_report.py
                    optimizer_app_path = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)),
                        "admin_optimizer_report.py",
                    )

                    # Set optimizer ID in environment so the app can access it
                    # Use COMET_OPTIMIZER_ID if not already set
                    if "COMET_OPTIMIZER_ID" not in os.environ:
                        os.environ["COMET_OPTIMIZER_ID"] = optimizer_id

                    # Launch streamlit with the app (Streamlit will automatically open the browser)
                    sys.argv = ["streamlit", "run", optimizer_app_path]
                    stcli.main()
                except Exception as e:
                    print("ERROR launching Streamlit app: " + _exception_text(e))
                    if parsed_args.debug:
                        raise
                    sys.exit(1)
            else:
                # Generate JSON report
                try:
                    # Get API key and optimizer URL from config or arguments
                    from comet_ml.config import get_config, get_optimizer_address

                    config_obj = get_config()

                    # Get API key from parsed args, config, or environment
                    api_key = parsed_args.api_key
                    if not api_key:
                        try:
                            api_key = config_obj["comet.api_key"]
                        except (KeyError, TypeError):
                            api_key = os.environ.get("COMET_API_KEY")

                    # Get optimizer URL from config
                    optimizer_url = get_optimizer_address(config_obj)

                    result = generate_json_report(
                        optimizer_id=optimizer_id,
                        api_key=api_key,
                        optimizer_url=optimizer_url,
                    )
                    if result:
                        print(f"\nOptimizer report generated successfully: {result}")
                    else:
                        print("ERROR: Failed to generate optimizer report")
                        sys.exit(1)
                except Exception as e:
                    print("ERROR: " + _exception_text(e))
                    if parsed_args.debug:
                        import traceback

                        traceback.print_exc()
                    sys.exit(1)
        elif parsed_args.ACTION == "growth-report":
            try:
                preloaded = None
                if parsed_args.chargeback_report:
                    try:
                        # Explicit utf-8, matching what the CSV export writes:
                        # a snapshot with non-ASCII usernames or workspace
                        # names would otherwise fail to load under a non-UTF-8
                        # locale (LANG=C on a cron/systemd box).
                        with open(
                            parsed_args.chargeback_report, encoding="utf-8"
                        ) as fp:
                            preloaded = json.load(fp)
                    except (OSError, ValueError) as exc:
                        # Distinct from the "needs an admin key" message: this
                        # is a bad local file, not an auth or endpoint problem.
                        print(
                            "ERROR: could not read --chargeback-report %r: %s"
                            % (parsed_args.chargeback_report, exc)
                        )
                        sys.exit(1)
                    if not isinstance(preloaded, dict):
                        # `build()` treats `chargeback is None` as "fetch it
                        # live", so a file containing JSON `null` would
                        # silently fall back to the API -- and then blame the
                        # admin endpoint for what is actually a bad local
                        # file. Any non-object payload is a bad snapshot.
                        print(
                            "ERROR: --chargeback-report %r does not contain a "
                            "chargeback report (expected a JSON object, got "
                            "%s)."
                            % (
                                parsed_args.chargeback_report,
                                type(preloaded).__name__,
                            )
                        )
                        sys.exit(1)
                    # Section presence is NOT checked here: `build()` applies
                    # the same rule to both the snapshot and the live fetch,
                    # so duplicating it meant two implementations that could
                    # (and did) disagree about whether one missing section
                    # was enough to block.
                if parsed_args.no_html and not parsed_args.csv_dir:
                    print("ERROR: --no-html requires --csv-dir (nothing to write).")
                    sys.exit(1)
                generate_growth_report(
                    api,
                    parsed_args.WORKSPACE,
                    window=parsed_args.window,
                    units=parsed_args.units,
                    output=parsed_args.output,
                    no_open=parsed_args.no_open,
                    active_window=parsed_args.active_window,
                    leaderboard_top_n=parsed_args.leaderboard_top_n,
                    exclude_personal=parsed_args.exclude_personal,
                    personal_pattern=parsed_args.personal_pattern,
                    csv_dir=parsed_args.csv_dir,
                    no_html=parsed_args.no_html,
                    chargeback=preloaded,
                    mpm=parsed_args.mpm,
                )
            except GrowthReportError as e:
                # `_exception_text`, not `str(e)`: a broken `__str__` would
                # raise here and skip the `sys.exit(1)` below entirely.
                print("ERROR: " + _exception_text(e))
                sys.exit(1)
            except Exception as e:
                # Must exit non-zero: a CSV write failure (unwritable
                # --csv-dir, or one pointing at a file) that exited 0 would
                # report success to a scheduler while shipping nothing.
                # Rendering must not itself raise, or the exit is skipped and
                # the outer handler returns 0 -- defeating the guarantee.
                print("ERROR: " + _exception_text(e))
                if parsed_args.debug:
                    import traceback

                    traceback.print_exc()
                sys.exit(1)

    except KeyboardInterrupt:
        if parsed_args.debug:
            raise
        else:
            # 130 (128 + SIGINT) is the shell convention for an interrupted
            # command. Exiting 0 told a scheduler the run succeeded.
            print("Canceled by CONTROL+C")
            sys.exit(130)
    except Exception as exc:
        if parsed_args.debug:
            raise
        else:
            # Every error path in this function must exit non-zero. `admin` is
            # run unattended -- a monthly growth-report cron, a CI usage
            # report -- where the exit code is the only signal anything reads.
            # Printing "ERROR: ..." and returning 0 reported success while
            # producing nothing.
            print("ERROR: " + _exception_text(exc))
            sys.exit(1)


def main(args):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    get_parser_arguments(parser)
    parsed_args = parser.parse_args(args)
    admin(parsed_args)


if __name__ == "__main__":
    # Called via `python -m cometx.cli.admin ...`
    main(sys.argv[1:])
