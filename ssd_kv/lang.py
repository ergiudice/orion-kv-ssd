"""The language of the terminal: Italian, or English with ORION_LANG=en
(Start Orion.command sets it)."""
import os

ENGLISH = os.environ.get("ORION_LANG", "").lower().startswith("en")
LEAVE = ("esci", "exit", "quit")


def say(italian, english):
    return english if ENGLISH else italian
