from __future__ import annotations

# The following code is inspired from: https://github.com/ericcurtin/lm-pull/blob/main/lm-pull.py
import os
import platform
from typing import IO, Any, TextIO

# Windows has no fcntl; there File opens and closes but never locks.
UNIX_LOCKS = platform.system() != "Windows"
if UNIX_LOCKS:
    import fcntl


class File:
    """An open file that can hold an exclusive lock (Unix only), for a download in progress.

    Use it as a context manager, or call close(): the lock is released and the file closed
    there, so a caller can rename the file right after. __del__ still closes as a fallback.
    """

    def __init__(self) -> None:
        self.file: IO[Any] | None = None
        self.fd = -1

    def __enter__(self) -> File:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def open(self, filename: str | os.PathLike[str], mode: str) -> IO[Any]:
        self.file = open(filename, mode)
        return self.file

    def lock(self) -> int:
        """Takes an exclusive, non-blocking lock. Returns 0 when locked (or on Windows, where
        nothing is locked) and 1 when another process holds the lock."""
        if self.file:
            self.fd = self.file.fileno()
            if UNIX_LOCKS:
                try:
                    fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except (BlockingIOError, OSError):
                    self.fd = -1
                    return 1
        return 0

    def close(self) -> None:
        """Releases the lock and closes the file. Safe to call more than once."""
        if self.fd >= 0 and UNIX_LOCKS:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            except OSError:
                pass  # The descriptor may already be closed
        self.fd = -1
        if self.file:
            self.file.close()
            self.file = None

    def __del__(self) -> None:
        self.close()


class PlainFile:
    def __init__(self, filename: str, content: str = ""):
        self.filename = filename
        self.content = content

    def write(self, dirpath: str) -> None:
        dirpath = os.path.expanduser(dirpath)
        with open(os.path.join(dirpath, self.filename), "w") as f:
            f.write(self.content)
            f.flush()


class UnitFile:
    def __init__(self, filename: str):
        self.filename = filename
        self.sections: dict[str, dict[str, list[str]]] = {}

    def add(self, section: str, key: str, value: str = "") -> None:
        if section not in self.sections:
            self.sections[section] = {}
        if key not in self.sections[section]:
            self.sections[section][key] = []
        self.sections[section][key].append(value)

    def write(self, dirpath: str) -> None:
        dirpath = os.path.expanduser(dirpath)
        with open(os.path.join(dirpath, self.filename), "w") as f:
            self._write(f)

    def _write(self, f: TextIO) -> None:
        """Writes the "comment" section's keys as bare lines first, then each other section."""
        comments = self.sections.get('comment', {})
        for section in comments:
            f.write(f'{section}\n')

        for section, section_items in self.sections.items():
            if section == "comment":
                continue
            f.write(f'[{section}]\n')
            for key, values in section_items.items():
                for value in values:
                    f.write(f'{key}={value}\n')
            f.write('\n')
