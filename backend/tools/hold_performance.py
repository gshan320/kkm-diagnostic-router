#!/usr/bin/python3
"""[Linux] Run a command with the desktop's Performance power mode held on.

    tools/hold_performance.py <command> [args...]

Uses the power-profiles D-Bus API that GNOME's own Power Mode switch uses
(tuned-ppd on Fedora). No root needed. The hold ends by itself when this process
does, so the laptop returns to the user's chosen mode. KKM_HOLD_PERFORMANCE=0
turns it off. If the hold cannot be taken the command runs anyway.

System Python on purpose: PyGObject comes with GNOME, not with the project venv.
"""
import os
import signal
import subprocess
import sys

NAME = "net.hadess.PowerProfiles"


def hold():
    """The bus connection; the hold lives exactly as long as it does."""
    from gi.repository import Gio, GLib
    bus = Gio.bus_get_sync(Gio.BusType.SYSTEM)
    bus.call_sync(NAME, "/net/hadess/PowerProfiles", NAME, "HoldProfile",
                  GLib.Variant("(sss)", ("performance", "Local model running", "kkm-diagnostic-router")),
                  None, Gio.DBusCallFlags.NONE, 5000, None)
    return bus


if len(sys.argv) < 2:
    sys.exit(__doc__)
bus = None
if os.environ.get("KKM_HOLD_PERFORMANCE", "1") != "0":
    try:
        bus = hold()
    except Exception as exc:  # noqa: BLE001 - an optimisation, never a failure
        print(f"Performance mode not held ({exc}); continuing.", file=sys.stderr)
child = subprocess.Popen(sys.argv[1:])
for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(sig, lambda s, _f: child.send_signal(s))
code = child.wait()
sys.exit(code if code >= 0 else 128 - code)
