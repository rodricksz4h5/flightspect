"""Which paths flightspect may read and write.

The same rules as tdmslens: absolute paths only after expansion, no device or
namespace paths, no Windows network paths unless the server is allowed, and links
checked without being followed to a network share.
"""

from __future__ import annotations

import os
import re
import stat
from typing import Any, Optional

MAX_TEXT = 300                 # characters of a path or name shown in a message
MAX_PATH_CHARS = 32_767        # the longest path Windows accepts
MAX_LINK_DEPTH = 40            # links followed while checking a path
UNC_HOSTS_ENV = "FLIGHTSPECT_UNC_HOSTS"  # servers whose network paths may be opened, comma-separated


class FlightSpectError(ValueError):
    """A request that cannot be served; the message is meant for the caller."""


def text(value: Any) -> str:
    value = str(value)
    return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + f"... ({len(value)} characters)"


def os_reason(exc: BaseException) -> str:
    return text(getattr(exc, "strerror", None) or str(exc) or type(exc).__name__)


_REFUSED_ROOTS = ("/proc", "/dev", "/sys")
_NT_NAMESPACE = re.compile(r"^(?:[\\/]{2}[.?][\\/]|\\\?\?\\)")
_UNC = re.compile(r"^[\\/]{2}([^\\/]*)")
_VERBATIM = re.compile(r"^(?:\\\\\?\\|\\\?\?\\)")  # \\?\ and \??\ prefixes of a link target

# True lets every network path through; the command line sets it, since a person typed the path.
allow_all_unc = False


def _unc_refusal(path: str) -> Optional[str]:
    """Why a Windows network path may not be opened, or None.

    Opening a path on a network server makes Windows sign in to that server with the
    user's credentials, so a path that came from a prompt could hand them to anyone.
    Servers listed in FLIGHTSPECT_UNC_HOSTS are allowed; mapped drive letters are local paths.
    """
    if os.name != "nt" or allow_all_unc:
        return None
    m = _UNC.match(path)
    if not m:
        return None
    host = m.group(1).lower()
    allowed = {h.strip().lower() for h in os.environ.get(UNC_HOSTS_ENV, "").split(",") if h.strip()}
    if host and host in allowed:
        return None
    return (f"Refusing network path {text(path)}: server {text(host)!r} is not listed in "
            f"{UNC_HOSTS_ENV}. To allow it, set {UNC_HOSTS_ENV}={text(host)} where this tool runs, "
            "or use a mapped drive letter.")


def clean_path(raw: Any, name: str = "path") -> str:
    """The absolute form of ``raw`` after the rules that need no disk access; nothing is touched."""
    if not isinstance(raw, str) or not raw.strip():
        raise FlightSpectError(f"'{name}' must be a non-empty string")
    if len(raw) > MAX_PATH_CHARS:
        raise FlightSpectError(f"'{name}' is {len(raw):,} characters long; paths are at most {MAX_PATH_CHARS:,}")
    path = os.path.expanduser(raw.strip())
    if "\x00" in path:
        raise FlightSpectError(f"'{name}' contains a NUL character")
    if os.name == "nt" and _NT_NAMESPACE.match(path):
        raise FlightSpectError(f"Refusing {text(path)}: device and namespace paths are not files")
    path = os.path.abspath(path)  # a relative path inside a network folder becomes a network path here
    if os.name == "nt" and ":" in os.path.splitdrive(path)[1]:
        raise FlightSpectError(f"Refusing {text(path)}: alternate data streams (name:stream) are not files")
    refusal = _unc_refusal(path)
    if refusal:
        raise FlightSpectError(refusal)
    if _under_refused_root(path):
        raise FlightSpectError(f"Refusing {text(path)}: device and process paths are not files")
    return path


def admit_input(raw: Any, suffixes: tuple, name: str = "path") -> str:
    """Return the absolute path of an existing regular file with one of ``suffixes``."""
    path = clean_path(raw, name)
    if not path.lower().endswith(suffixes):
        raise FlightSpectError(f"{name} must end in {', '.join(suffixes)}: {text(path)}")
    real = followed(path)
    if real != path and not real.lower().endswith(suffixes):
        raise FlightSpectError(f"{name}: {text(path)} is a link to a file that does not end in {', '.join(suffixes)}")
    try:
        st = os.stat(path)
    except FileNotFoundError:
        raise FlightSpectError(f"File not found: {text(path)}") from None
    except (OSError, ValueError) as exc:
        raise FlightSpectError(f"Cannot access {text(path)}: {os_reason(exc)}") from None
    if not stat.S_ISREG(st.st_mode):
        raise FlightSpectError(f"{name}: {text(path)} is not a regular file")
    return path


def admit_output(raw: Any, sources: tuple, overwrite: bool, suffixes: tuple, name: str = "out") -> str:
    """Return the absolute path an export may be written to, or raise FlightSpectError."""
    path = clean_path(raw, name)
    if not path.lower().endswith(suffixes):
        raise FlightSpectError(f"{name} must end in {' or '.join(suffixes)}: {text(path)}")
    _check_links(path)
    parent = os.path.dirname(path)
    if not os.path.isdir(parent):
        raise FlightSpectError(f"Directory not found: {text(parent)}")
    if os.path.lexists(path):
        if os.path.islink(path) or not os.path.isfile(path):
            raise FlightSpectError(f"{text(path)} exists and is not a regular file")
        if any(_same_file(path, s) for s in sources if s):
            raise FlightSpectError(f"{name} is a file being read")
        if not overwrite:
            raise FlightSpectError(f"{text(path)} exists; pass overwrite=true to replace it")
        real = os.path.realpath(path)
        if not real.lower().endswith(suffixes):
            # an 8.3 short name (NOTES~1.CSV) can stand for a file with another suffix
            raise FlightSpectError(f"{name}: {text(path)} is another name for {text(real)}, which does not "
                                   f"end in {' or '.join(suffixes)}")
    return path


def followed(path: str) -> str:
    """The file ``path`` really is, after links: checked first, so a link to a network share
    is refused before anything follows it."""
    _check_links(path)
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        return path
    return path if os.path.normcase(real) == os.path.normcase(path) else real


def _under_refused_root(path: str) -> bool:
    return any(path == r or path.startswith(r + "/") for r in _REFUSED_ROOTS)


def _check_links(path: str) -> None:
    """Refuse a path that leads through a link to a network share or to a device or process path.

    On Windows, links are read with lstat and readlink, which do not follow them, so a
    link to a network share is refused without Windows connecting to it.
    """
    if os.name == "nt":
        _check_links_nt(path, 0)
        return
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        return
    if _under_refused_root(real):
        raise FlightSpectError(f"Refusing {text(path)}: it leads to a device or process path")


def _check_links_nt(path: str, depth: int) -> None:
    drive, rest = os.path.splitdrive(path)
    _walk_nt(path, drive + "\\", [p for p in re.split(r"[\\/]+", rest) if p], depth)


def _walk_nt(path: str, root: str, parts: list, depth: int) -> None:
    """Check each component below ``root`` for links, following each link's target."""
    if depth > MAX_LINK_DEPTH:
        raise FlightSpectError(f"Refusing {text(path)}: too many links")
    current = root
    for i, part in enumerate(parts):
        current = os.path.join(current, part)
        try:
            st = os.lstat(current)
        except (OSError, ValueError):
            return  # missing: nothing further to follow
        if not getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            continue
        try:
            target = os.readlink(current)
        except (OSError, ValueError):
            continue  # a reparse point that is not a link (a cloud placeholder, for example)
        target = _VERBATIM.sub("", target)
        if re.match(r"(?i)^\\?(?:GLOBALROOT|Device)\\", target):
            # an NT device path (GLOBALROOT\Device\Mup\host\... is a network share): never follow
            raise FlightSpectError(f"Refusing {text(path)}: it leads to a device path")
        if target[:4].upper() == "UNC\\":
            target = "\\\\" + target[4:]
        elif target[:7].lower() == "volume{":
            # a mounted local volume: keep checking inside it, from its \\?\Volume{...}\ root
            vol, _, inside = target.partition("\\")
            rest = [p for p in re.split(r"[\\/]+", inside) if p] + list(parts[i + 1:])
            _walk_nt(path, "\\\\?\\" + vol + "\\", rest, depth + 1)
            return
        if not os.path.isabs(target):
            target = os.path.join(os.path.dirname(current), target)
        target = os.path.abspath(target)
        refusal = _unc_refusal(target)
        if refusal:
            raise FlightSpectError(f"{text(path)} leads to a network share. {refusal}")
        _check_links_nt(os.path.join(target, *parts[i + 1:]), depth + 1)
        return


def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False
