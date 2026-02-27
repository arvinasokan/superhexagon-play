"""Test keyboard input: verify accessibility permissions and key simulation."""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from input.controller import GameController


def main():
    print("=== Input Controller Test ===\n")
    print("This will send keyboard inputs to the focused application.")
    print("Make sure Super Hexagon is the focused window!\n")
    print("Starting in 3 seconds...")
    time.sleep(3)

    controller = GameController()

    try:
        # Test left
        print("Pressing LEFT for 1 second...")
        controller.perform_action(1)
        time.sleep(1)

        # Test nothing
        print("Releasing (do nothing) for 0.5 seconds...")
        controller.perform_action(0)
        time.sleep(0.5)

        # Test right
        print("Pressing RIGHT for 1 second...")
        controller.perform_action(2)
        time.sleep(1)

        # Test rapid switching
        print("Rapid left/right switching (10 times)...")
        for i in range(10):
            controller.perform_action(1 if i % 2 == 0 else 2)
            time.sleep(0.1)

        # Test space
        print("Releasing all, then pressing SPACE...")
        controller.release_all()
        time.sleep(0.3)
        controller.press_space()

        print("\nDone! If the triangle moved in-game, input is working correctly.")

    finally:
        controller.release_all()
        print("All keys released.")


if __name__ == "__main__":
    main()
