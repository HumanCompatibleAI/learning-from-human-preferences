#!/usr/bin/env python3
"""Simple script to read keyboard input and display keys pressed."""

import inputs

def main():
    print("Keyboard Reader Started!")
    print("Press keys to see them displayed. Press Ctrl+C to exit.\n")
    
    try:
        while True:
            events = inputs.get_key()
            for event in events:
                if event.ev_type == 'Key':
                    state = 'pressed' if event.state == 1 else 'released'
                    print(f"Key {event.code}: {state}")
    except KeyboardInterrupt:
        print("\n\nExiting...")

if __name__ == "__main__":
    main()
