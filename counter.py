from pynput import keyboard

TARGET_KEYS = {"a", "s", "k", "l"}
counts = {key: 0 for key in TARGET_KEYS}


def print_counts():
    summary = " | ".join(f"{k}: {counts[k]}" for k in ("a", "s", "k", "l"))
    print(f"\r{summary}", end="", flush=True)


def on_press(key):
    try:
        char = key.char.lower()
        if char in counts:
            counts[char] += 1
            print_counts()
    except AttributeError:
        # Special keys (like Shift, Ctrl, Esc) don't have a .char attribute
        pass


def on_release(key):
    if key == keyboard.Key.esc:
        print("\nStopped. Final counts:")
        for k in ("a", "s", "k", "l"):
            print(f"  {k}: {counts[k]}")
        return False  # Stops the listener


print("Counting presses for [a, s, k, l]. Press ESC to quit.")
print_counts()

with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
    listener.join()