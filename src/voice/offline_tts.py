"""Render one sentence with the OS speech engine (pyttsx3) into a WAV file.

Run as a separate process by tts.Pyttsx3TTS:

    python -m src.voice.offline_tts OUT.wav   (text on stdin)

Why a process and not a thread: pyttsx3 keeps one engine per process, bound to the COM
thread that created it, and runAndWait() hung when called again from another thread. A
process can be killed on timeout and can't block the caller's shutdown.
"""

import sys


def main() -> None:
    import pyttsx3

    out = sys.argv[1]
    text = sys.stdin.buffer.read().decode("utf-8")  # the parent sends UTF-8; the console code page may differ
    engine = pyttsx3.init()
    engine.save_to_file(text, out)
    engine.runAndWait()


if __name__ == "__main__":
    main()
