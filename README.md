# flightspect

Find what went wrong in a PX4 flight log, from the command line or from an AI agent over MCP.
flightspect reads ULog files (`.ulg`, the logs PX4 writes to its SD card) and returns compact
JSON: what happened and when, with the evidence for each finding, plus the vehicle, flight
modes, PX4's own messages, and exact statistics or bounded slices of any logged topic. It
reads files only: it never connects to a vehicle and never downloads anything.

A flight log holds hundreds of topics sampled up to a kilohertz; a language model given a
preview will guess. flightspect reads all of it and says where things happen. For example, a
public log whose pilot wrote "probably propeller lost"
([Flight Review](https://review.px4.io/plot_app?log=06834b93-1a62-456b-8a79-bf41eb2b6f15)):

```console
$ flightspect check 06834b93-1a62-456b-8a79-bf41eb2b6f15.ulg
```
```json
{
  "firmware": "1.11.1",
  "first_anomaly_while_armed": {
    "severity": "warning", "category": "motors", "t": 41.044,
    "title": "Motor 2 saturated at maximum",
    "detail": "Motor output 2 stayed at 99% of its range or more for 14.8 s while the other motors averaged below 80% (19% in the first stretch; ...",
    "basis": "flightspect"
  },
  "findings": [
    {"t": 41.24, "severity": "critical", "title": "Roll beyond 60°", "basis": "px4-param",
     "detail": "Roll reached -71° in flight; FD_FAIL_R=60° is the angle at which PX4's failure detector declares loss of control"},
    {"t": 41.53, "severity": "critical", "title": "Failure detector: roll", "basis": "px4", "count": 3},
    {"t": 44.8, "severity": "warning", "title": "Failsafe triggered", "basis": "px4"},
    {"t": 81.342, "severity": "critical", "title": "The log ends in flight", "basis": "px4"}
  ]
}
```
(Output shortened.) Motor 2 went to full output 0.5 s before PX4's failure detector fired,
while the other three dropped to about a fifth: the controller was trying to hold up the arm
that had lost its propeller.

## Tools

| Tool | What it returns |
|---|---|
| `ulog_check` | Findings with a time, severity, evidence and basis (below). Checks: failsafes and their causes (RC or data link lost, low battery, geofence, ...), flight termination, PX4's failure detector, motors stopped by the kill switch or PX4's lockdown, disarming in the air, a log that ends in flight, free fall, battery warnings and disconnection, vibration and accelerometer clipping, EKF faults (by name) and rejected measurements, GPS loss, one motor saturated while the others are not, attitude beyond the failure detector's limit or away from its setpoint, logger dropouts, and the errors PX4 logged. Checks the log has no data for are listed in `skipped_checks` with the reason. |
| `ulog_info` | The vehicle, hardware and firmware, UTC start time, each flight (armed, takeoff, landing), the flight-mode timeline, PX4's logged errors and warnings and its events (decoded with the definitions the log carries), logger dropouts, and every topic with its sample count and rate, paged. With `params`, the parameters whose names contain that text and any changed in flight. |
| `ulog_stats` | Over every sample of up to 20 topics: per field the min and max with their times, mean, standard deviation, number of changes and the longest run of one value; per topic the sample period and its largest gaps. Optionally within a time window. |
| `ulog_read` | One topic's fields as `[t, value]` points, at most `max_points` per field (default 500, fewer when many fields are read). Longer windows keep the lowest and highest value of each bucket, so spikes survive (`minmax`), or every k-th value (`decimate`). |
| `ulog_export` | One topic to a new `.csv` or `.tsv` file: a row per sample with the time and the chosen fields. |

Times are seconds from the start of the log, as Flight Review shows them. A second instance
of a topic is named `sensor_accel:1`; fields are named as pyulog names them (`xyz[0]`).

### What a finding's basis means

| Basis | Meaning |
|---|---|
| `px4` | PX4 itself flagged it: a failsafe, the failure detector, a disarm reason, an estimator flag, a logged error. |
| `px4-param` | A limit taken from the vehicle's own parameters, for example roll beyond `FD_FAIL_R`. |
| `flight-review` | Flight Review's limit: vibration (`accel_vibration_metric`) above 4.9 m/s² is a warning and above 9.8 m/s² critical, for PX4 1.13 and later. |
| `flightspect` | A limit chosen here, stated in the detail: one motor at 99% or more for 1 s while the others average below 80%; attitude more than 20° from its setpoint for 1 s (multicopters, not in Acro; from PX4 1.16 the setpoint is read from its quaternion). |
| `measured` | A value from the log with no judgement, such as the lowest battery voltage. |

`first_anomaly_while_armed` is the earliest warning or critical finding while armed, usually
the place to start reading. Repeated findings (the failure detector toggling, say) are
reported once with a count and their first times.

PX4 has renumbered some of the values it logs. Disarm reasons (renumbered in 1.18),
failure-detector bits (1.13 and 1.14 differ), flight-mode numbers PX4 reused, and failsafe
flags it renamed are read with the tables of the log's firmware, taken from PX4's message
definitions on each release tag. A log without a firmware release says which readings are
possible instead of picking one.

Motor outputs come from `actuator_motors` (PX4 1.14 and later) or from the `actuator_outputs`
instance that drives the motors, scaled by the PWM limits in force for that firmware
(`PWM_MAIN_MINn/MAXn` with control allocation, otherwise `PWM_MAIN_MIN/MAX` or
`PWM_MIN/MAX`). Accelerometer clipping is counted from `vehicle_imu_status`'s running totals,
not from the 1 Hz `sensor_accel` samples.

## Install

```console
pip install flightspect            # CLI and Python API
pip install flightspect-mcp        # plus the MCP server (the flightspect-mcp command)
```

Python 3.10 or newer. Dependencies: [pyulog](https://github.com/PX4/pyulog) (BSD-3-Clause),
the PX4 project's ULog reader, and numpy.

### Claude Code, Cursor and other MCP clients

```console
claude mcp add flightspect -- uvx flightspect-mcp
```

The first `uvx` launch downloads the server and its dependencies, which can take longer
than a client's startup timeout (30 seconds in Claude Code). If the server does not connect
the first time, start it again, or install it once so it starts at once:

```console
uv tool install flightspect-mcp
claude mcp add flightspect -- flightspect-mcp
```

Or in a client's JSON configuration:

```json
{"mcpServers": {"flightspect": {"command": "uvx", "args": ["flightspect-mcp"]}}}
```

The four reading tools are marked read-only; `ulog_export` is marked as writing.

### Hermes Agent

The `hermes/` folder is a Hermes plugin with the same five tools. It applies Hermes' read
denylist to every log it reads (and to the file a link leads to) and Hermes' write denylist
to every export.

### Command line and Python

```console
flightspect check flight.ulg
flightspect info flight.ulg --params MC_ROLL
flightspect stats flight.ulg battery_status vehicle_status --start 120 --stop 180
flightspect read flight.ulg vehicle_attitude --fields q[0] q[1] --max-points 200
flightspect export flight.ulg sensor_combined imu.csv
```

```python
import flightspect
flightspect.check("flight.ulg")
flightspect.stats("flight.ulg", ["battery_status"], start_s=120, stop_s=180)
flightspect.read("flight.ulg", "vehicle_attitude", fields=["q[0]"], max_points=200)
```

## Limits

Every result is size-capped: 100 topics per `ulog_info` page (up to 1000), 50 listed errors
and warnings (up to 200), 200 mode changes, 500 parameters, 20 topics and 64 fields per call,
5000 points per field (8000 over all fields by default, 40,000 at most), 50 distinct logged
messages as `ulog_check` findings (the rest counted), 1,000,000 characters per result and
2000 per error. `ulog_export` stops at `max_rows` (default 1,000,000), at 4 GiB, or after
600 seconds, and says so. Logs up to 2 GiB are read.

pyulog reads a log into memory, so before it runs flightspect walks the file's message
headers once and refuses files that would make pyulog's memory or time unbounded: a topic
layout that expands past 20,000 fields through nested types, more than 100,000 records of
an unknown type or data without a subscription, more than 1,000,000 logger dropouts or
text messages, or more than 1 MiB of bytes that are not messages (pyulog steps through
those one byte at a time). Real PX4 logs have a few hundred fields per topic and thousands
of such records at most. The walk takes about 2 seconds on a 290 MB log. Embedded event definitions are decompressed up to 4 MiB
and 200,000 JSON arrays and objects (PX4's own: 160 kB and about 1,500).

On a laptop CPU (i7-1260P), a 290 MB log takes 14 to 20 seconds and 390 MB of memory for
`ulog_info`, which reads every topic, and 12 to 15 seconds and 80 MB for `ulog_check`, which
reads only the topics it uses; calls on different logs run in parallel; `ulog_stats`, `ulog_read` and `ulog_export` read only the topics
asked for.

A log cut off by a crash or power loss is read up to the cut and marked `truncated`; a log
with damaged bytes is read past them where pyulog can resynchronise and marked `corrupt`.
Neither is ever quoted back: a file that is not a ULog is refused with the reason.

An export is written to a temporary file in the destination folder and moved into place when
complete; it never replaces a file unless `overwrite` is true (not even one created while the
export ran), and never the log it reads. Field names that start with `=`, `+`, `-`, `@`, a
tab or a carriage return get a leading `'`, so a spreadsheet shows them as text.

What flightspect cannot see: a crash whose cause left no trace in the log (no flag, no
saturation, no attitude excursion), or a cause outside the logged topics. Before PX4 1.14,
DShot and UAVCAN motor outputs are not in PWM units, so the motor check does not apply to
them. Findings are
evidence to read, not a verdict, and the `flightspect`-basis limits are heuristics.

## Network paths (Windows)

Opening a path on a network server (`\\server\share\...`) makes Windows sign in to that
server with your credentials, so a path that came from a prompt could hand them to a
stranger. The MCP server, the Hermes plugin and the Python API therefore refuse network
paths unless the server is listed in `FLIGHTSPECT_UNC_HOSTS`. Alternate data streams
(`file:stream`) are refused, and an export may not replace a file through an 8.3 short name
that stands for a file with another suffix. The same applies to a local
symbolic link or junction that leads to a share; links are read without being followed, so
Windows does not connect while the path is checked. To allow your servers:

```console
FLIGHTSPECT_UNC_HOSTS=labserver1,nas2
```

Set it in the environment the server runs in (for an MCP client, in its `env` setting).
Mapped drive letters such as `Z:\Logs` are ordinary paths and always work, and the
`flightspect` command line accepts any path you type.

## How it is tested

- **Synthetic flights with known faults.** The tests write ULog files byte by byte
  (`tests/ulogw.py`) with an RC loss, a kill switch under two firmware numberings, the
  failure detector toggling, one motor or all motors at maximum, a 70° roll, free fall,
  battery warnings and a cut-off end, parse them with pyulog, and check each finding's time
  and wording, including what must *not* be reported (a link already down at power-on, a
  flag raised on the ground, tracking error in Acro or on a VTOL).
- **pyulog as the oracle** on its own test logs: topic and sample counts, parameters, and
  statistics, extremes and exported rows against direct numpy computations.
- **Damaged and hostile files**: the same log cut at 29 offsets and with random bytes
  overwritten twelve times; files of a few hundred bytes whose nested topic layouts would
  need gigabytes; floods of unknown, dropout and orphan records; compressed event
  definitions that would inflate into millions of objects; non-finite values in the header;
  and thousands of distinct error messages. Every call returns a result or a stated
  refusal, and nothing pyulog prints reaches standard output (where it would corrupt the
  MCP stream), also when several calls parse at once.
- **Public flight logs**: 36 logs from [PX4 Flight Review](https://review.px4.io) chosen by
  their pilots' descriptions (firmware 1.7 to 1.16, quad, hexa, octo, fixed wing and VTOL).
  Not included here.

  | Logs | With a critical finding | With a `flightspect`-basis finding |
  |---|---|---|
  | 12 described as hardware or software crashes | 11 | 8 |
  | 5 described as pilot crashes (one never armed) | 3 | 3 |
  | 9 not described as crashes | 2: a log ending in flight (PX4's land detector), and vibration in Flight Review's red band on a flight its pilot titled "Altitude Instability" | 0 |

  The crash without a critical finding ("Flight 2 (Crash)", 1.13.3) has no flag, saturation
  or attitude excursion in its log; its only trace is a logged "Disarming denied! Not
  landed".
- The tests run on the oldest supported pyulog (1.2), numpy (1.25) and MCP SDK (2.0) as well
  as the newest, on Linux, Windows and macOS. The MCP server is tested over stdio with the
  MCP client SDK, and the Hermes plugin against Hermes' own denylists.

`flightspect-mcp` is a small package that installs `flightspect[mcp]` and provides the
command.

<!-- mcp-name: io.github.rodricksz4h5/flightspect -->

## License

MIT. pyulog is BSD-3-Clause. The two test logs in `tests/data` come from pyulog under its
licence.
