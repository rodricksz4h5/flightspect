# flightspect-mcp

The MCP server of [flightspect](https://github.com/rodricksz4h5/flightspect): five tools that let an
AI agent find what went wrong in a PX4 flight log (ULog `.ulg`).

- `ulog_check`: failsafes and their causes, PX4's failure detector, disarming in the air, a log
  that ends in flight, free fall, battery warnings, vibration and clipping, EKF faults, GPS loss,
  saturated motors and attitude beyond its limits, each with its time, evidence and basis.
- `ulog_info`: vehicle, firmware, flights, flight modes, PX4's messages and events, and every
  topic with its rate.
- `ulog_stats`: exact statistics over every sample of a topic.
- `ulog_read`: a topic's fields over time, reduced to a bounded number of points so spikes stay
  visible.
- `ulog_export`: one topic to a new CSV file.

It reads files only: it never connects to a vehicle and never downloads anything.

This package contains no code of its own; it installs `flightspect` with the MCP SDK and
provides the `flightspect-mcp` command.

```console
claude mcp add flightspect -- uvx flightspect-mcp
```

Or in a client's JSON configuration:

```json
{"mcpServers": {"flightspect": {"command": "uvx", "args": ["flightspect-mcp"]}}}
```

Documentation: https://github.com/rodricksz4h5/flightspect

<!-- mcp-name: io.github.rodricksz4h5/flightspect -->
