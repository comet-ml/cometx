# cometx admin

To use the `cometx admin` functions, you must be in an environment with Python installed.

First, install the `cometx` Python library:

```shell
pip install cometx --upgrade
```

Next, copy your COMET_API_KEY. Login into your Comet installation, and click on your image in the upper-righthand corner, select **API Key**, and click on key to copy:

![image](https://github.com/user-attachments/assets/25d8f65b-974c-41d3-8709-4a63072d54a6)

Finally run the following:

```shell
export COMET_API_KEY=<COPY YOUR API KEY HERE>

cometx admin chargeback-report 2024-09 # for older Comet installations
cometx admin chargeback-report         # for newer Comet installations
```

## Exit codes

Every `cometx admin` subcommand reports its outcome through the exit code, so
it is safe to run unattended (cron, systemd, CI):

| Code | Meaning |
|---|---|
| `0` | Success — the requested output was produced |
| `1` | Error — the reason is printed as `ERROR: ...`, and nothing (or nothing complete) was written |
| `130` | Interrupted with CONTROL+C |

Add `--debug` to any subcommand to get the full traceback instead of the
one-line error.

## Advanced

If your installation does not support Comet Smart Keys, or your host is at an unusual location, you can also use the `--host` flag as shown:

```shell
cometx admin chargeback-report --host https://another-url.com
```

## chargeback-report

The chargeback report contains the following fields in JSON format:

- **"numberOfUsers":** total user entries in the report
- **"createdAt":** date the report was generated,
- **"organizationId":** The Comet org id

Each user entry in the report contains:

- **“username”:** The user’s Comet username.
- **“email”:** The user’s email address associated with Comet.
- **“created_at”:** The date the user was created.
- **“deletedAt”:** The date the user was deleted (for deleted users only).
- **“suspended”**: boolean flag true/false to indicate if the user has been suspended.
- **“uiUsageCount”**: Number of UI interactions a user has made.
- **“uiUsageUpdateTs”**: Timestamp of the last update to uiUsageCount.
- **"sdkUsageCount"**: Number of SDK interactions a user has made.
- **"sdkUsageUpdateTs":** Timestamp of the last update to sdkUsageCount.

On servers that report Opik usage per workspace, the report also contains:

- **"opikSpanCount":** Opik spans logged in the report month, across all workspaces.
- **"opikSpanDataAvailableFrom":** The first day span data exists, so a zero can be told apart from "no data yet".
- **"opikSpanCountsThrough":** The last day the counts include (spans arrive a day behind).
- **"serviceAccounts":** Each service account, with its spans in the report month per workspace. Service accounts are not licensed users and don't count towards `numberOfUsers`.
- Per workspace: **"opikSpanCount"**, **"opikProjects"** (spans per Opik project) and **"opikSpanUsers"** (spans per user, with `"serviceAccount": true` on service accounts).

### Anonymized report

```shell
cometx admin chargeback-report --anonymize
```

Saves `comet-chargeback-report-anonymized.json`, in which usernames, workspace names and project names are replaced by pseudonyms, and emails and workspace and project ids are left out. A personal workspace gets its user's pseudonym. Counts and service-account names are kept. The same user gets the same pseudonym throughout the report. Pseudonyms stay the same across reports only when the server sets `CHARGEBACK_REPORT_PSEUDONYM_KEY`.

If the server doesn't support anonymization it returns the full report; `cometx` then saves nothing and exits with an error. The saved file can be passed to `cometx admin growth-report --chargeback-report`.

## usage-report

Generate a PDF usage report with experiment counts and statistics for one or more workspaces/projects, or
start an interactive web application for dynamically creating charts and statistics.

### PDF Generation Basic Usage

```shell
cometx admin usage-report WORKSPACE
cometx admin usage-report WORKSPACE/PROJECT
cometx admin usage-report WORKSPACE1 WORKSPACE2
cometx admin usage-report WORKSPACE/PROJECT1 WORKSPACE/PROJECT2
```

### Interactive Web App

Launch an interactive Streamlit web app to select workspaces and projects from dropdown menus:

```shell
cometx admin usage-report --app
```

<img width="1638" height="839" alt="image" src="https://github.com/user-attachments/assets/abdeab5e-a138-43c9-baab-0a6aa070afb6" />


### PDF Generation Options

- **`--units {month,week,day,hour}`**: Time unit for grouping experiments (default: `month`)
  - `month`: Group by month (YYYY-MM format)
  - `week`: Group by ISO week (YYYY-WW format)
  - `day`: Group by day (YYYY-MM-DD format)
  - `hour`: Group by hour (YYYY-MM-DD-HH format)

- **`--max-experiments-per-chart N`**: Maximum number of workspaces/projects per chart (default: 100). If more workspaces/projects are provided, multiple charts will be generated.

- **`--no-open`**: Don't automatically open the generated PDF file after generation.

- **`--app`**: Launch interactive Streamlit web app instead of generating PDF.

### Examples

```shell
# Generate a report for a single workspace
cometx admin usage-report my-workspace

# Generate a report for multiple projects
cometx admin usage-report my-workspace/project1 my-workspace/project2

# Generate a report grouped by week instead of month
cometx admin usage-report workspace1 workspace2 --units week

# Generate a report grouped by day without auto-opening
cometx admin usage-report workspace --units day --no-open

# Launch interactive web app
cometx admin usage-report --app
```

### Output

The usage report generates a PDF file containing:

- **Summary statistics**: Total experiments, users, run times, GPU utilization
- **Experiment count charts**: Grouped by the specified time unit (month, week, day, or hour)
- **GPU utilization charts**: If GPU data is available for the experiments
- **GPU memory utilization charts**: If GPU data is available for the experiments

Multiple workspaces/projects are combined into a single chart with a legend. If more workspaces/projects are provided than the `--max-experiments-per-chart` limit, multiple charts will be generated.

When using the `--app` flag, an interactive web interface is launched where you can:
- Select workspace and project from dropdowns
- View statistics and charts interactively
- Change time units and regenerate reports

## growth-report

Generate an organization growth & adoption report as a single self-contained
HTML page, built entirely from the **admin chargeback report**. Distinct from
`usage-report` (an experiment-count PDF): `growth-report` gives an org-wide view
of workspaces, users, and platform adoption, broken down by workspace/department.

**Requires an admin user's API key.** The report is derived entirely from the
admin chargeback endpoint, which accepts only server admins (users in the
server's admin user list) and, on self-hosted installs, organization admins of
the install's organization. Workspace roles such as Manage don't count. With any
other key the command prints an error and exits non-zero — there is no fallback.
If the server restricts admin calls to localhost, even an admin key is refused
("invalid connection") from anywhere else.

### Basic Usage

```shell
cometx admin growth-report
cometx admin growth-report my-workspace
cometx admin growth-report my-workspace another-workspace
```

Chargeback data is org-wide by default. If one or more workspaces are given, the
report is scoped to just those workspaces.

### Options

- **`WORKSPACE ...`**: Zero or more workspaces to scope the report to. If omitted, the report is org-wide.
- **`--units {month,week,day,hour}`**: Chart bucket granularity (default: `month`). Charts render all-time history at this granularity — a separate concept from `--window`.
- **`--window WINDOW`**: Relative analysis window for the growth KPIs, e.g. `7d`, `14d`, `30d`, `90d`, `2w`, `6m`, `1y` (default: `7d`). Format `\d+[dwmy]`: `d`=days, `w`=weeks (×7 days), `m`=months (≈30 days), `y`=years (≈365 days).
- **`--output PATH`**: Output HTML file path (default: `growth_report.html`).
- **`--active-window WINDOW`**: Activity window for the users layer, e.g. `30d`/`60d` (default: `60d`). A user counts as *active* when their last-used timestamp falls within this window.
- **`--leaderboard-top-n N`**: Top/bottom N size for the leaderboards section (default: `5`).
- **`--exclude-personal`**: Drop workspaces whose name matches `--personal-pattern` from the chargeback data (default: off; has no effect without `--personal-pattern`).
- **`--personal-pattern REGEX`**: Regex used with `--exclude-personal` to identify personal-workspace names to drop, e.g. `'^user-'` (default: none).
- **`--no-open`**: Don't automatically open the generated HTML file after generation.
- **`--csv-dir DIR`**: Also write Glue-ready CSV fact tables (`growth_users.csv`, `growth_workspaces.csv`, `growth_org_kpis.csv`) into `DIR`. `DIR` is created if it doesn't exist.
- **`--no-html`**: Skip the HTML report. Requires `--csv-dir` (otherwise there is nothing to write, and the command errors out).
- **`--mpm`**: Include MPM presence — whether each workspace uses MPM and how many models it monitors (registry models flagged `is_monitored`). Chargeback has no MPM data, so this is collected from `/api/mpm/v3/workspaces` (one call, covering the workspaces the API key's user belongs to) and, for the rest, the REST v2 model registry (one request per registry model). The key's user must be an **organization admin** (or a member of every workspace) for this to be complete. That's a different check from the one chargeback applies: the chargeback endpoint accepts server admins, while the registry lets organization admins read every workspace. For a workspace the user isn't a member of, a key that isn't an organization admin gets only the workspace's *public* models, so private monitored models are silently missed and the workspace still counts as checked. Off by default because of the extra requests.
- **`--chargeback-report FILE`**: Read the chargeback report from a local JSON file (as saved by `cometx admin chargeback-report`) instead of calling the chargeback endpoint. Useful for CSV-only pipelines that already have a saved snapshot, or for re-running without re-fetching it. Note this skips the *chargeback* request only — the report still queries `/api/admin/service-accounts` to classify accounts, and falls back to a name-pattern heuristic if that request fails (`service_account_source` records which was used).

### The two time concepts

- **`--units`** is the *chart granularity*: every chart shows the complete all-time history bucketed at this resolution.
- **`--window`** is the *KPI analysis window*: the "New in {window} (% of base)" growth KPIs compare accounts/workspaces created in the last `--window` against those that existed before it.

### Growth rates

The growth KPIs are computed from chargeback `createdAt` timestamps:
`new_in_window / count_before_window × 100`, where `count_before_window` is the
count that existed before `window.start` and `new_in_window` is the count created
inside `[window.start, window.end]`. Workspace creation is proxied from each
workspace's earliest member `createdAt`.

### Examples

```shell
# Org-wide report, default 7-day window
cometx admin growth-report

# 30-day window, scoped to two workspaces
cometx admin growth-report --window 30d my-workspace another-workspace

# Write to a file without auto-opening
cometx admin growth-report --no-open --output growth.html

# 30-day activity window and top/bottom-10 leaderboards, excluding personal
# workspaces named like "user-..."
cometx admin growth-report --active-window 30d --leaderboard-top-n 10 \
  --exclude-personal --personal-pattern '^user-'
```

### Output

The report generates a single self-contained HTML file containing:

- An **Organization overview (chargeback)** section with org-wide KPIs (Total workspaces, Total EM projects, New in {window} (% of base), Active workspaces %, plus MPM workspaces and Monitored models with `--mpm`), a workspace platform-mix chart (EM / Opik / both / neither), workspace total-vs-active and added-vs-deleted charts, and a by-workspace table (with an MPM models column under `--mpm`).
- A **Users** section with Total / Active (`--active-window`) / Active % / New in {window} KPIs, plus active-vs-total, adoption-rate, per-capability, and user-churn charts.
- A **Leaderboards** section ranking workspaces (by experiments and EM projects, exact from chargeback; by Opik spans, exact for the report month on servers that report per-workspace spans; by MPM monitored models under `--mpm`) and users (by Opik spans and EM activity), as top-N and active-aware bottom-N. Metrics with no data are omitted.
- A **Personal vs Service accounts** section splitting experiments / data / spans between personal and service accounts. Service accounts are identified from the admin service-accounts API and the chargeback's own service-account list when available, falling back to a labeled regex heuristic; the source is shown in the panel hint. On servers that report per-workspace spans, the spans split covers the report month and includes spans logged with service accounts; otherwise it sums the per-user lifetime totals, which never include service accounts.

### Caveats

- **Chargeback is required.** The whole report is derived from the admin chargeback report; without admin access the command errors out (non-zero exit).
- **Workspace "created" is a proxy** — the earliest member `createdAt` in that workspace, since chargeback has no workspace-creation timestamp. The added-vs-deleted "deleted" series is also a best-effort proxy (all members removed) and typically reads ~0.
- **"Total projects" counts EM projects only** — chargeback's per-workspace `projects[]` covers Experiment Management. Opik usage comes from the per-workspace span counts for the report month on servers that report them; older servers carry Opik only as a per-user span count, and the platform mix then uses an Opik per-user proxy. MPM comes only from `--mpm`, below, and is excluded from the platform mix.
- **MPM comes from `--mpm`, not chargeback.** It reflects which models are monitored *now*, so past months can't be reconstructed; a trend builds up from monthly `--csv-dir` exports. A workspace whose MPM lookup fails is reported as unknown (empty in the CSV), never as zero, and the report says how many workspaces were checked. Counts are only complete when the key's user is an organization admin or a member of every workspace (see `--mpm`). `nb_models_registered` from the monthly usage report is not used: it counts every registry model and overstates MPM adoption.
- **The people layer degrades independently.** If the chargeback payload parses but a section's inputs are missing, a warning is printed and only that section is dropped — the rest of the report still generates.

### CSV export

In addition to (or instead of) the HTML report, `growth-report` can write three
flat, Glue-ready CSV fact tables — intended for an S3 → Glue → Athena →
QuickSight pipeline. They export the underlying parsed records rather than the
HTML report's display-formatted strings, so a Glue crawler infers correct
numeric/date types instead of typing everything as `string`.

#### Flags

- **`--csv-dir DIR`**: Write the CSV files into `DIR` (created if missing). Can be combined with the normal HTML output, or with `--no-html` for CSV-only runs.
- **`--no-html`**: Skip the HTML report entirely. Requires `--csv-dir` — with neither, there is nothing to write and the command exits with an error.
- **`--chargeback-report FILE`**: Read a previously saved chargeback JSON file (from `cometx admin chargeback-report`) instead of re-fetching it. Combine with `--csv-dir` to regenerate CSVs from a snapshot. This skips the chargeback request only — `/api/admin/service-accounts` is still queried to classify accounts (see `service_account_source`), so it is not a fully offline mode.

#### Files written

| File | Grain |
|---|---|
| `growth_users.csv` | one row per non-deleted user |
| `growth_workspaces.csv` | one row per workspace |
| `growth_org_kpis.csv` | one row per org-level metric (long format) |

**`growth_users.csv`**: `report_date, username, email, created_at, last_used_at, em_last_used_at, opik_last_used_at, is_suspended, is_service_account, experiment_count, data_logged_mb, opik_span_count, deleted_at`

`deleted_at` is always empty on emitted rows — deleted users are excluded from
this table. The column exists so it is present and typed for a Glue crawler.
Use the `deleted_users` KPI to see how many were excluded.

**`growth_workspaces.csv`**: `report_date, workspace, member_count, num_projects, num_experiments, data_mb, mpm_enabled, num_monitored_models, opik_span_count, opik_service_account_span_count`

`opik_span_count` is the Opik spans logged in the workspace during the chargeback's report month, and `opik_service_account_span_count` the part of it logged with service accounts. Both are empty when the server doesn't report per-workspace spans. On such servers `growth_org_kpis.csv` also gets `opik_spans`, plus the `label` metrics `opik_span_data_available_from` and `opik_span_counts_through`.

`mpm_enabled` is `1`/`0` (so `SUM(mpm_enabled)` counts MPM workspaces) and `num_monitored_models` is a count; both are empty unless `--mpm` was given and that workspace could be checked. With `--mpm`, `growth_org_kpis.csv` also gets `mpm_workspaces`, `total_monitored_models`, `mpm_workspaces_unchecked`, and `mpm_member_lookup`. That last one is a `label` metric: its `metric_text` says how the `/api/mpm/v3/workspaces` call went (`ok`, `refused` for a 401/403, `not_found` for a 404, or `error`). Anything but `ok` means every workspace was checked through the registry instead. `refused` is the one to watch: the counts may be low, because the registry hides private models in other workspaces from users who aren't organization admins. The two totals cover only the workspaces that could be checked, so they are exact only when `mpm_workspaces_unchecked` is 0; otherwise they are lower bounds, and the HTML report labels them that way.

**`growth_org_kpis.csv`**: `report_date, metric_name, metric_value, metric_unit, metric_text` — long format so new metrics arrive as new rows without ever changing the Glue schema. `metric_unit` is one of `count`, `percent`, `megabytes`, `label`.

`metric_value` is strictly numeric (or empty), so Glue types it as a number and QuickSight can aggregate it without casts. Metrics whose payload is text carry unit `label`, leave `metric_value` empty, and put their value in `metric_text` (empty for every numeric metric).

The `label` metrics describe how the run was produced: `service_account_source` (`admin_api` or `heuristic`), `spans_scope` (`report_month` when `personal_spans` / `service_spans` come from the per-workspace counts, `lifetime` when they sum the per-user totals) and `scope`, which is one of:

| `scope` | Meaning |
|---|---|
| `organization` | Org-wide: no `--workspace` filter, and `--exclude-personal` dropped nothing |
| `organization_excluding_personal` | No `--workspace` filter, but `--exclude-personal` dropped at least one workspace |
| `workspaces:a,b` | The workspaces actually present in the export |

`scope` describes what the export *contains*, not what was requested. When a `--workspace` filter names something that produced no rows — misspelled, non-existent, or dropped by `--exclude-personal` — a `scope_requested` metric records what was asked for, so the discrepancy is visible rather than silent. Whenever `--exclude-personal` dropped workspaces, an `excluded_personal_workspaces` count says how many, alongside either scope form.

This matters because a filtered export is otherwise byte-shaped exactly like an org-wide one — same filenames, same headers, the totals simply read lower — so without the label it would silently overwrite a genuine org-wide partition. The HTML report's header carries the same provenance in words (`Org-wide excluding personal: …`), so the two outputs of one run cannot disagree.

#### `report_date` convention

`report_date` is the UTC date the run happened, e.g. `2026-09-03`. It is a
plain column on every row of every file — the files are flat, not written into
partition directories. On upload to S3, partition by this column, e.g.:

```
s3://your-bucket/growth-reports/report_date=2026-09-03/growth_users.csv
```

The partition keeps Athena scans cheap; the column keeps each file
self-describing on its own. A re-run on a different day produces a new
partition rather than overwriting the previous run's data.

#### Glue conventions

- lowercase `snake_case` column names
- ISO-8601 dates (`YYYY-MM-DD`), no locale formatting
- plain numbers — no thousands separators, no `%` suffixes
- booleans as `0` / `1`
- empty field (not a sentinel) for a missing value — this is what Glue reads as `NULL`
- stable column order — future additions are appended to the right, never inserted
- header row always present, even when there are zero data rows

#### Caveat: no workspace column in `growth_users.csv`

`growth_users.csv` has no `workspace` column. Chargeback reports
`experiment_count` / `data_logged_mb` / `opik_span_count` per user, not per
(user, workspace), so a user belonging to multiple workspaces appears exactly
once, with totals reported whole — this keeps `SUM(experiment_count)` over the
file correct with no `DISTINCT` handling required. The consequence is that
**per-workspace user breakdowns (e.g. "top users within workspace X") are not
answerable from `growth_users.csv` alone** — there is no user↔workspace link
in this export. Exact per-workspace totals (`member_count`, `num_projects`,
`num_experiments`, `data_mb`) live in `growth_workspaces.csv` instead.

#### Caveat: `total_users` and the users table count different things

The `total_users` KPI in `growth_org_kpis.csv` will not always equal the number
of data rows in `growth_users.csv`. This is intentional — the two answer
different questions. `total_users` is a licensing/adoption metric and **excludes
suspended accounts** (it is the denominator behind `active_users_pct`, which
measures how many of the seats you are paying for are actually in use), while
`growth_users.csv` is a per-user fact table with **one row per non-deleted
user**, suspended accounts included. For an organization with suspended or
deleted accounts the two numbers therefore differ. Because the users table
carries `is_suspended`, a dashboard can reproduce either definition from the row
data — `COUNT(*)` for non-deleted users, or `COUNT(*) FILTER (WHERE
is_suspended = 0)` to match `total_users`.

Two KPIs make this explicit rather than leaving it to be derived:

- **`users_in_table`** — the exact number of data rows in `growth_users.csv`
- **`deleted_users`** — how many roster accounts were excluded as deleted

Use `users_in_table` to reconcile; do **not** compute the row count as
`total_users - deleted_users + suspended`. That arithmetic undercounts whenever
an account is both deleted *and* suspended, since such an account is missing
from `total_users` and also counted in `deleted_users`, so subtracting removes
it twice.

On a real deployment: `total_users` 434, `deleted_users` 27, `users_in_table`
408.

#### Examples

```shell
# Write CSVs alongside the usual HTML report
cometx admin growth-report --csv-dir ./out

# CSV-only, no HTML
cometx admin growth-report --csv-dir ./out --no-html

# Regenerate CSVs from a saved chargeback snapshot (skips the chargeback
# request; service-accounts is still queried)
cometx admin growth-report --chargeback-report report.json --csv-dir ./out
```

To see the exact shape of the output before wiring up a pipeline, run the
command against any workspace with `--csv-dir`. Every file is written with its
full header, so a Glue crawler can infer the schema even from a run whose
optional sections are empty.

#### When the export is refused

An export that would degrade to *nothing* is refused rather than written: the
command prints why and exits non-zero, leaving `--csv-dir` untouched. A
header-only file is indistinguishable in Glue from an org that genuinely has
no users, and a monthly scheduler would record the run as a success. This
happens when:

- the chargeback report is missing its `users` or `workspaces` section, or could not be parsed
- a `--workspace` filter matched no workspaces, or matched only workspaces with no members
- `--exclude-personal` removed every workspace

The HTML report has no such restriction — it renders its empty sections
honestly. Passing `--csv-dir` is what turns an empty result into an error, so
`cometx admin growth-report` on its own still produces a report in each of
these cases.

Each of the three tables is staged to a private temporary file and moved into
place only after all three have been written. The realistic failure — a write
dying partway, a full disk — therefore publishes nothing at all, rather than
leaving one fresh file beside two stale ones.

This is not a transaction. Files already moved are not rolled back, and POSIX
has no atomic multi-file rename, so a commit that fails at the very last step
(or a reader walking the directory during it) can still see a mixed set. **The
exit code is the signal to trust**: it is non-zero in every one of these cases.
Check it before uploading, and the question does not arise.

Reference the three filenames explicitly rather than globbing the directory: a
process killed outright (SIGKILL, a lost node) can leave a `.tmp` file behind,
which a glob would sweep into the upload.
