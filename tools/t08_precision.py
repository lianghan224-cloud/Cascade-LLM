"""Bind the per-forward numerical policy to its actual execution context.

No device access. A direct diagnostic may lack a separately recorded launch.
A protected replay must supply all physical launches, including local cuts.
"""
from .practical_device import RUNTIME_ENV, require
from .t06_gemm_proof import _fields, _int, _same
from .t08_protocol import logical_devices


def startup_policy(observed, pid):
    """Return the thread-independent policy of the launched physical worker."""
    from layer_streaming.execution_precision import validate_policy
    sample = observed["policy"]
    policy = validate_policy(sample, observed["card"])
    require(_int(pid) and sample["pid"] == pid, "precision recorded by a different worker")
    # These variables, unlike optional cuBLAS settings, are set by the launcher.
    _fields(sample["env"], {k: v for k, v in RUNTIME_ENV.items() if k in sample["env"]},
            "protected runtime environment")
    return policy


def _observations(rows, opened, work, index, launch):
    """Only the service pump can differ from the launch/CLI or remote driver.

    A non-fused pump can be replaced between idle service trials. The local
    pipeline computes all its cuts on that same pump for a given microbatch.
    Background transfer, completion and HTTP threads are not compute workers.
    """
    from layer_streaming.execution_precision import verify_observations
    pid, driver = opened["pid"], opened["thread"]
    require(_int(pid) and _int(driver), "invalid numerical worker")
    _fields(opened, dict(event="rank_open", rank=index, session=work["session"],
                         local_device="cuda:0", logical_device=logical_devices(work)[index],
                         precision="torch.bfloat16"), "precision context")
    card = None
    if launch is not None:
        card = launch["card"]
        expected = startup_policy(launch, pid)
        require(launch["policy"]["thread"] == driver, "precision launch thread mismatch")
    pump = "http" in work and (index == 0 or work.get("local"))
    active = current = None
    steps, threads = [], {}
    for row in rows:
        name = row["event"]
        if name not in ("stage_start", "stage_done", "precision", "inflight"):
            continue
        batch = row["microbatch"]
        _fields(row, dict(rank=index, session=work["session"], pid=pid), "execution worker")
        require(_int(row["thread"]) and _int(batch, 0), "invalid execution thread or microbatch")
        if name == "stage_start":
            require(active is None and batch not in threads and (pump or row["thread"] == driver),
                    "foreign or overlapping stage worker")
            active = batch
            threads[batch] = row["thread"]
        elif name == "inflight":
            require(index == 0 and threads.get(batch) == row["thread"], "different dispatch worker")
        else:
            require(active == batch and threads[batch] == row["thread"], "wrong stage or precision worker")
            if name == "precision":
                require(current is None, "duplicate precision observation")
                current = row
            else:
                require(current is not None, "stage missing numerical policy")
                steps.append(current)
                active = current = None
    require(active is None, "incomplete precision stage")
    policy = verify_observations(steps, card, pid=pid)
    if launch is not None:
        require(_same(policy, expected), "forward precision differs from launch")
    return pid, driver, threads, policy


def check_logs(logs, work, *, launches=None):
    """Ordered logical ranks. Launches are ordered by physical worker."""
    if work.get("device", "cpu") != "cuda":
        require(launches is None, "unexpected CUDA precision launch")
        return
    count = len(work["layer_counts"])
    local = work.get("local", False)
    physical = 1 if local else count
    require(len(logs) == count and count > 0 and (launches is None or
            len(launches) == physical and all(type(x) is dict for x in launches)),
            "missing rank precision evidence")
    pids = set()
    for index, log in enumerate(logs):
        rows = iter(log)
        opened = next(rows, None)
        require(opened is not None, "missing numerical worker")
        launch = None if launches is None else launches[0 if local else index]
        actual = _observations(rows, opened, work, index, launch)
        pids.add(actual[0])
        if index == 0:
            first = actual
        elif local:
            require(actual == first, "inconsistent execution context across local cuts")
    require(len(pids) == physical, "wrong numerical process ownership")


def protected_run(run, work, launches):
    """Audit protected evidence through the same join, without reading tensor files."""
    from .t08_cli_trace import _entries
    require(work["device"] == "cuda" and launches, "missing protected numerical launches")
    logs = [_entries(run / f"rank-{i}.jsonl", work["session"], i,
                     last_rank=len(work["layer_counts"])-1, timing=work.get("timing", False))
            for i in range(len(work["layer_counts"]))]
    try:
        check_logs(logs, work, launches=launches)
    finally:
        for log in logs:
            log.close()
