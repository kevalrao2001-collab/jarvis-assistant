"""File system skills: list, read, write, search, organize, open."""
from __future__ import annotations

import datetime as dt
import os
import shutil
from pathlib import Path

from jarvis.skills import util
from jarvis.skills.base import tool
from jarvis.skills.registry import Context

HOME = Path.home()

SAFE_ROOTS = [HOME, Path("C:/Users/Public"), Path("C:/Users/keval/OneDrive/Desktop"),
              Path("C:/Users/keval/Downloads"), Path("C:/Users/keval/Documents")]


def _expand(path: str) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(path.strip().strip('"'))))
    if not p.is_absolute():
        p = HOME / p
    return p


def register(ctx: Context, reg) -> None:
    @tool("list_files", "List the contents of a folder. Use for 'what's on my desktop' etc.")
    async def list_files(path: str = "~", pattern: str = "*", limit: int = 40):
        p = _expand(path)
        if not p.exists():
            return f"Folder not found: {p}"
        items = sorted(p.glob(pattern))[: int(limit)]
        listing = []
        for it in items:
            kind = "dir " if it.is_dir() else "file"
            size = it.stat().st_size if it.is_file() else 0
            listing.append({"name": it.name, "type": kind, "size": size})
        return {"path": str(p), "count": len(listing), "items": listing}

    @tool("read_file", "Read the contents of a text file (optionally first N lines).")
    async def read_file(path: str, max_chars: int = 4000):
        p = _expand(path)
        if not p.exists():
            return f"No file at {p}"
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            return f"Couldn't read: {exc}"
        return {"path": str(p), "chars": len(text), "content": text[: int(max_chars)]}

    @tool("write_file", "Create or overwrite a text file with content.")
    async def write_file(path: str, content: str, append: bool = False):
        p = _expand(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with open(p, mode, encoding="utf-8") as fh:
            fh.write(content)
        return {"speech": f"Saved to {p.name}.", "path": str(p)}

    @tool("search_files", "Search for files by name across common folders.")
    async def search_files(query: str, limit: int = 10):
        query = query.lower()
        hits = []
        for root in SAFE_ROOTS:
            if not root.exists():
                continue
            for dirpath, _dirs, files in os.walk(root):
                for f in files:
                    if query in f.lower():
                        hits.append(str(Path(dirpath) / f))
                        if len(hits) >= int(limit):
                            return {"results": hits}
        return {"results": hits, "note": f"found {len(hits)} matches"}

    @tool("recent_files", "List the most recently modified files in a folder (default Downloads).")
    async def recent_files(path: str = "~/Downloads", limit: int = 10):
        p = _expand(path)
        if not p.exists():
            return f"No folder at {p}"
        files = [f for f in p.iterdir() if f.is_file()]
        files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        out = []
        for f in files[: int(limit)]:
            out.append({"name": f.name,
                        "modified": dt.datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")})
        return {"results": out}

    @tool("open_file_or_folder", "Open a file or folder in the default application / Explorer.")
    async def open_file_or_folder(path: str):
        p = _expand(path)
        if not p.exists():
            return f"Nothing at {p}"
        util.open_with_default(p)
        return {"speech": f"Opening {p.name}."}

    @tool("create_folder", "Create a new folder.")
    async def create_folder(path: str):
        p = _expand(path)
        p.mkdir(parents=True, exist_ok=True)
        return {"speech": f"Created folder {p.name}."}

    @tool("move_file", "Move or rename a file/folder.")
    async def move_file(source: str, destination: str):
        s, d = _expand(source), _expand(destination)
        if not s.exists():
            return f"Nothing at {s}"
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(s), str(d))
        return {"speech": f"Moved {s.name} to {d}."}

    @tool("delete_file", "Delete a file (sends it to the Recycle Bin when possible).")
    async def delete_file(path: str):
        p = _expand(path)
        if not p.exists():
            return f"Nothing at {p}"
        try:
            import send2trash
            send2trash.send2trash(str(p))
        except Exception:
            p.unlink()
        return {"speech": f"Deleted {p.name}."}

    @tool("disk_usage", "Show free/total space for a drive.")
    async def disk_usage(drive: str = "C:"):
        import shutil
        d = drive.strip()
        if len(d) == 1:
            d = d + ":"
        root = d + "\\"
        try:
            u = shutil.disk_usage(root)
        except OSError as exc:
            return f"Can't read {drive}: {exc}"
        return {"speech": f"{drive} has {u.free / 1e9:.1f} GB free of {u.total / 1e9:.1f} GB."}

    reg.add(list_files); reg.add(read_file); reg.add(write_file)
    reg.add(search_files); reg.add(recent_files); reg.add(open_file_or_folder)
    reg.add(create_folder); reg.add(move_file); reg.add(delete_file); reg.add(disk_usage)