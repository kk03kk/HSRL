"""Game-server lifecycle from the client's GameNetLogger, without active probes."""

import hashlib
import re

from log_tail import event_time


ROUTE = re.compile(r"address=\s*([^,]+),\s*game=(\d+),\s*client=(\d+),")


class NetworkLifecycle:
    def __init__(self):
        self.status = "unknown"
        self.match = None
        self.setup_at = None
        self.closed_at = None
        self.established_match = None
        self.pending_reconnect = False
        self.reconnected = False

    def feed(self, line, anchor):
        if "Network.GotoGameServe()" in line and "game=" in line:
            route = ROUTE.search(line)
            self.match = hashlib.sha256("|".join(route.groups()).encode()).hexdigest()[:24] if route else None
            reconnect = "reconnecting=True" in line
            self.status = "reconnecting" if reconnect else "connecting"
            self.pending_reconnect = reconnect and self.match is not None and self.match == self.established_match
            self.reconnected = False
            self.setup_at = None
            self.closed_at = None
        elif "Network.DisconnectFromGameServer()" in line and "Reason: EndGameScreen" in line:
            if self.status == "connected" and self.match is not None:
                self.closed_at = event_time(line, anchor)
            self.status = "closed"
            self.established_match = None
            self.pending_reconnect = False
            self.reconnected = False
        elif "Network.OnGameServerDisconnectEvent()" in line:
            if self.status != "closed":
                self.status = "disconnected"
                self.setup_at = None
                self.reconnected = False
        elif "Network.OnGameServerConnectEvent()" in line and "error code" in line:
            self.status = "restoring" if "error code ERROR_OK" in line else "disconnected"
            self.setup_at = None
            self.reconnected = False
        elif "GameMgr.OnGameSetup()" in line and self.match is not None and self.status == "restoring":
            self.setup_at = event_time(line, anchor)
            if self.setup_at is not None:
                self.status = "connected"
                self.established_match = self.match
                self.reconnected, self.pending_reconnect = self.pending_reconnect, False

    def matches(self, created_at):
        return (self.status == "connected" and self.setup_at is not None and created_at is not None
                and created_at >= self.setup_at)

    def closed_match(self, created_at, outcome_at):
        return (self.status == "closed" and self.match is not None and self.setup_at is not None
                and created_at is not None and outcome_at is not None and self.closed_at is not None
                and self.setup_at <= created_at <= outcome_at <= self.closed_at)
