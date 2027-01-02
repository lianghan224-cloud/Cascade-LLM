"""Admission calculations independent of stores and providers."""

from dataclasses import dataclass

from .types import host_index


def pages_for_tokens(token_count, page_size):
    token_count = host_index(token_count, "token_count")
    page_size = host_index(page_size, "page_size")
    if token_count < 0 or page_size <= 0:
        raise ValueError("token_count must be non-negative and page_size positive")
    return (token_count + page_size - 1) // page_size


def page_reserve(value, page_count=None, *, name="reserved_free_pages"):
    """A plan or live pool may reserve fewer pages than its physical capacity."""
    reserved = host_index(value, name)
    if reserved < 0:
        raise ValueError(name + " must not be negative")
    if page_count is not None and reserved >= page_count:
        raise ValueError(name + " must be smaller than page_count")
    return reserved


@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    required_pages: int
    available_pages: int
    reserved_pages: int
    reason: object = None


def decide_admission(token_capacity, page_size, free_pages, reserved_pages=0):
    required = pages_for_tokens(token_capacity, page_size)
    # Outstanding reservations may exceed the current free supply. Keep
    # that shortfall distinct from an invalid negative reservation.
    reserved = page_reserve(reserved_pages, name="reserved_pages")
    balance = host_index(free_pages, "free_pages") - reserved
    admitted = required <= balance
    return AdmissionDecision(
        admitted=admitted,
        required_pages=required,
        available_pages=max(0, balance),
        reserved_pages=reserved,
        reason=(None if admitted else "insufficient_free_pages"),
    )
