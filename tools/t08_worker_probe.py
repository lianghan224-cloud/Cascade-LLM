"""Opt-in, file-coordinated CPU/Gloo overlap probe. No timed sleep as proof."""

from time import monotonic, sleep


def attach_cpu_hold(trace, *, first, last, timeout):
    entered = trace.directory / "hold-enter"
    released = trace.directory / "hold-release"
    returned = trace.directory / "return-posted"
    blocked = False

    def wait_for(path):
        deadline = monotonic() + timeout
        while not path.exists():
            if monotonic() >= deadline:
                raise TimeoutError("other PP rank did not reach " + path.name)
            sleep(0.001)

    def point(name, ticket, **details):
        nonlocal blocked
        if trace.rank == first and ticket.step == 0:
            if name == "before_compute" and ticket.microbatch == 1:
                wait_for(entered)
            if name == "before_collect":
                if not entered.exists() or ticket.microbatch < 1:
                    raise RuntimeError("hold probe needs independent in-flight work")
                # B's actual stage, send and any cancellation precede release.
                trace("hold_release", microbatch=ticket.microbatch)
                released.touch(exist_ok=False)
                wait_for(returned)
                trace("duplex_pending", microbatch=ticket.microbatch)
        if trace.rank == last and ticket.microbatch == 0:
            if name == "gemm" and not blocked:
                # capture_gemm_shapes calls us *after* the first real GEMM.
                blocked = True
                trace("hold_enter", microbatch=ticket.microbatch)
                entered.touch(exist_ok=False)
                wait_for(released)
                trace("hold_exit", microbatch=ticket.microbatch)
            if name == "return_posted":
                returned.touch(exist_ok=False)

    trace.point = point
