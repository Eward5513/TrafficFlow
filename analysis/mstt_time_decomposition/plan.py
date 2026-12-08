"""Placeholder scheduler hook. Training does not wait on it. The audit stages fill this in."""

from __future__ import annotations


def schedule(state, ops, python, room) -> None:
    return None


def finished(state) -> bool:
    return False
