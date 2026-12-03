"""Checks shared by the agents."""

from typing import Any

from src.guards.input_guard import CheckedMessage


def require_checked(msg: Any) -> CheckedMessage:
    """Every agent calls this first. Anything that is not exactly a CheckedMessage is refused."""
    if type(msg) is not CheckedMessage:
        raise TypeError("agents only accept a CheckedMessage")
    return msg
