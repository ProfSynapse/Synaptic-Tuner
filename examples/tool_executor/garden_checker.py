"""Example external tool executor for the garden tool-loading scenario.

Reads one ``synaptic-tool-call/v1`` request from stdin and writes one JSON
reply to stdout. A real application would call its own validation code here.

Run by the operator only, for example:
    python -m SynthChat.run generate ... --tool-executor-config examples/tool_executor/executor.yaml
"""

import json
import sys

BEDS = {"bed-1", "bed-2"}


def check(tool, arguments):
    bed = arguments.get("bed")
    if bed is not None and bed not in BEDS:
        return {"status": "error", "error": f"Unknown bed {bed!r}. Known beds: {', '.join(sorted(BEDS))}."}
    if tool == "watering_set_schedule":
        hours, minutes = (int(part) for part in arguments["time"].split(":"))
        if hours > 23 or minutes > 59:
            return {
                "status": "error",
                "error": "time must be a real 24-hour time (00:00 to 23:59).",
                "classification": "wrong_arguments",
            }
        return {"status": "ok", "output": f"{bed} will be watered daily at {arguments['time']} for {arguments['minutes']} minutes."}
    if tool == "garden_list_beds":
        return {"status": "ok", "output": json.dumps(sorted(BEDS))}
    return {"status": "ok", "output": "done"}


def main():
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    if request.get("protocol") != "synaptic-tool-call/v1":
        sys.stderr.write("unsupported protocol\n")
        return 2
    reply = check(request["tool"], request["arguments"])
    sys.stdout.write(json.dumps(reply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
