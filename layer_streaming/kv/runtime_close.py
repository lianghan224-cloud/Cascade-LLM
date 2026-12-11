"""Retryable closing of the KV stores after ownership has quiesced."""


def close_stores(store, cpu_store):
    """Try both independent stores and keep the first failure as primary."""
    primary = None
    for component in (store, cpu_store):
        if component is None:
            continue
        try:
            component.close()
        except BaseException as error:
            if primary is None:
                primary = error
            else:
                try:
                    prior = tuple(getattr(primary, "kv_cleanup_errors", ()))
                    primary.kv_cleanup_errors = prior + (error,)
                except BaseException:
                    pass
    if primary is not None:
        raise primary
