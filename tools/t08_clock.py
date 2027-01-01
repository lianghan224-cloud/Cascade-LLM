"""Same-boot, same Linux time namespace for rank zero and the loopback client.

A monotonic value is meaningful only inside its clock domain. No wall-clock
fallback, PID-based offset fitting, cross-rank timestamp sorting or resuming
a partial trial. Never persist a raw host boot identifier.
"""
import os
from pathlib import Path
import time

from .practical_device import require
from .t07_selection import digest


SCHEMA = "cascade.t08.local-clock.v1"
CLOCK = "clock_gettime(CLOCK_MONOTONIC)"


def stamp(session, role):
    info = time.get_clock_info("monotonic")
    require(info.monotonic and not info.adjustable and info.implementation == CLOCK,
            "timing requires Linux CLOCK_MONOTONIC")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    ns = os.stat("/proc/self/ns/time")
    require(boot and ns.st_ino > 0 and session and role in ("client", "service"), "unknown clock scope")
    return dict(schema=SCHEMA, session=session, role=role, pid=os.getpid(),
                domain=digest([session, boot, ns.st_dev, ns.st_ino, info.implementation]),
                source=info.implementation, start_ns=time.monotonic_ns())


def pair(server, client, session):
    for row, role in ((server,"service"), (client,"client")):
        require(type(row) is dict and set(row) == {"schema","session","role","pid","domain","source","start_ns"}
                and row["schema"] == SCHEMA and row["role"] == role and row["source"] == CLOCK
                and type(session) is str and session and row["session"] == session
                and type(row["pid"]) is int and row["pid"] > 0
                and type(row["start_ns"]) is int and row["start_ns"] >= 0
                and type(row["domain"]) is str and len(row["domain"]) == 64
                and all(c in "0123456789abcdef" for c in row["domain"]), "invalid local timing identity")
    require(server["domain"] == client["domain"] and server["pid"] != client["pid"]
            and server["start_ns"] <= client["start_ns"], "clock domain, process or startup order mismatch")


def verify(directory, events, start, end):
    from .t08_protocol import load
    server = load(directory/"clock.json")
    client = load(directory/"client"/"clock.json")
    opened = events[0]
    pair(server, client, opened["session"])
    listening = [e["time_ns"] for e in events if e["event"] == "listening"]
    drained = [e["time_ns"] for e in events if e["event"] == "drained"]
    require(opened["event"] == "rank_open" and opened["pid"] == server["pid"]
            and len(listening) == len(drained) == 1
            and opened["time_ns"] <= server["start_ns"] <= listening[0]
            and client["start_ns"] <= start < end <= drained[0], "trial outside live clock interval")
    return dict(schema=SCHEMA, source=CLOCK, domain=server["domain"],
                server_pid=server["pid"], client_pid=client["pid"], receipt=digest([server, client]))
