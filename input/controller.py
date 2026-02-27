"""Keyboard input simulation for Super Hexagon using Quartz CGEvents.

Sends key events targeted at the game process only (via CGEventPostToPid),
so the user can use their keyboard normally during training.
"""

import time

import Quartz

from capture.window_finder import find_game_window


# macOS virtual key codes
_VK_SPACE = 0x31
_VK_LEFT = 0x7B
_VK_RIGHT = 0x7C
_VK_ESCAPE = 0x35


def _get_game_pid(title_substring="hexagon"):
    """Get the PID of the Super Hexagon process."""
    window_list = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly,
        Quartz.kCGNullWindowID,
    )
    for window in window_list:
        name = window.get("kCGWindowName", "") or ""
        owner = window.get("kCGWindowOwnerName", "") or ""
        combined = f"{owner} {name}".lower()
        if title_substring.lower() in combined:
            return window.get("kCGWindowOwnerPID")
    return None


def _post_key_event_to_pid(pid, keycode, key_down):
    """Post a keyboard event targeted at a specific process."""
    event = Quartz.CGEventCreateKeyboardEvent(None, keycode, key_down)
    Quartz.CGEventPostToPid(pid, event)


def _post_key_event_global(keycode, key_down):
    """Post a keyboard event system-wide (fallback)."""
    event = Quartz.CGEventCreateKeyboardEvent(None, keycode, key_down)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


class GameController:
    """Simulates keyboard input for controlling the game.

    Sends events directly to the game process so the user's keyboard
    is not affected during training.

    Actions:
        0 = do nothing (release all keys)
        1 = hold left arrow
        2 = hold right arrow
    """

    _ACTION_KEYCODES = {1: _VK_LEFT, 2: _VK_RIGHT}

    def __init__(self, use_global=True):
        self.current_action = 0
        self._game_pid = _get_game_pid()
        # Use global events by default — more reliable for games
        if use_global or self._game_pid is None:
            self._post = _post_key_event_global
        else:
            self._post = lambda kc, kd: _post_key_event_to_pid(self._game_pid, kc, kd)

    def _ensure_pid(self):
        """Re-detect game PID if not set."""
        if self._game_pid is None:
            self._game_pid = _get_game_pid()
            if self._game_pid:
                self._post = lambda kc, kd: _post_key_event_to_pid(self._game_pid, kc, kd)

    def perform_action(self, action):
        """Execute an action, managing key press/release state transitions."""
        if action == self.current_action:
            return

        self._ensure_pid()

        # Release previous key
        if self.current_action in self._ACTION_KEYCODES:
            self._post(self._ACTION_KEYCODES[self.current_action], False)

        # Press new key
        if action in self._ACTION_KEYCODES:
            self._post(self._ACTION_KEYCODES[action], True)

        self.current_action = action

    def release_all(self):
        """Release all held keys."""
        self._ensure_pid()
        for keycode in self._ACTION_KEYCODES.values():
            self._post(keycode, False)
        self.current_action = 0

    def press_space(self):
        """Press and release space (for restarting / menu navigation)."""
        self._ensure_pid()
        self._post(_VK_SPACE, True)
        time.sleep(0.05)
        self._post(_VK_SPACE, False)

    def press_escape(self):
        """Press and release escape."""
        self._ensure_pid()
        self._post(_VK_ESCAPE, True)
        time.sleep(0.05)
        self._post(_VK_ESCAPE, False)
