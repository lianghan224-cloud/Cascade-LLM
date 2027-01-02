"""Stable opt-in error categories shared between manifest clients and HTTP."""
def rejection(error):
    from .batch_scheduler import BatchAdmissionQueueFull
    if isinstance(error,BatchAdmissionQueueFull): return "queue_full"
    if isinstance(error,OSError): return "local_io"
    if isinstance(error,(ValueError,TypeError,KeyError)): return "invalid_input"
    return "execution_error"
