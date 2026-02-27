"""Find the Super Hexagon game window on macOS using Quartz."""

import subprocess

import Quartz
from AppKit import NSRunningApplication, NSApplicationActivateIgnoringOtherApps


def find_game_window(title_substring="hexagon"):
    """Find the Super Hexagon window and return its bounding region.

    Args:
        title_substring: Case-insensitive substring to match against window titles.

    Returns:
        dict with keys 'top', 'left', 'width', 'height' (in points, not pixels),
        or None if the window is not found.
    """
    window_list = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly,
        Quartz.kCGNullWindowID,
    )
    for window in window_list:
        name = window.get("kCGWindowName", "") or ""
        owner = window.get("kCGWindowOwnerName", "") or ""
        combined = f"{owner} {name}".lower()
        if title_substring.lower() in combined:
            bounds = window["kCGWindowBounds"]
            return {
                "top": int(bounds["Y"]),
                "left": int(bounds["X"]),
                "width": int(bounds["Width"]),
                "height": int(bounds["Height"]),
            }
    return None


def focus_game_window(title_substring="hexagon"):
    """Bring the Super Hexagon window to the foreground.

    Returns True if the window was found and focused.
    """
    window_list = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly,
        Quartz.kCGNullWindowID,
    )
    for window in window_list:
        name = window.get("kCGWindowName", "") or ""
        owner = window.get("kCGWindowOwnerName", "") or ""
        combined = f"{owner} {name}".lower()
        if title_substring.lower() in combined:
            pid = window.get("kCGWindowOwnerPID")
            if pid:
                app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
                if app:
                    app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
                    return True
    return False


def list_windows():
    """List all visible windows. Useful for debugging window title discovery."""
    window_list = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly,
        Quartz.kCGNullWindowID,
    )
    results = []
    for window in window_list:
        name = window.get("kCGWindowName", "")
        owner = window.get("kCGWindowOwnerName", "")
        bounds = window.get("kCGWindowBounds", {})
        if name or owner:
            results.append({
                "owner": owner,
                "name": name,
                "bounds": bounds,
            })
    return results


if __name__ == "__main__":
    print("All visible windows:")
    for w in list_windows():
        print(f"  [{w['owner']}] {w['name']} — {w['bounds']}")
    print()
    result = find_game_window()
    if result:
        print(f"Found Super Hexagon window: {result}")
    else:
        print("Super Hexagon window not found. Is the game running?")
