"""Information skills: time, date, weather, system status, news."""
from __future__ import annotations

import datetime as dt
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import psutil
import requests

from jarvis.skills.base import tool
from jarvis.skills.registry import Context


async def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024


def register(ctx: Context, reg) -> None:
    @tool("list_capabilities", "List what Jarvis can do for the user. Use when asked 'what can you do' or 'what are your capabilities'.")
    async def list_capabilities():
        return (
            "I can control your system (volume, apps, lock screen, screenshots), "
            "manage files (list, read, write, move, delete, search), "
            "search the web and Wikipedia, check weather and news, "
            "set and cancel reminders, remember facts and recall them, "
            "control media and windows, run shell commands, and proactively "
            "give you briefings and status updates."
        )

    @tool("get_time", "Get the current date and time, or a specific date property (year, month, day, hour, minute, weekday).")
    async def get_time(property: str = "now"):
        """property: now | date | time | year | month | day | weekday | hour | minute | timestamp"""
        now = dt.datetime.now()
        p = property.lower()
        if p == "date":
            return {"speech": now.strftime("%A, %B %d, %Y")}
        if p == "time":
            return {"speech": now.strftime("%I:%M %p")}
        if p == "year":
            return str(now.year)
        if p == "month":
            return now.strftime("%B")
        if p == "day":
            return str(now.day)
        if p == "weekday":
            return now.strftime("%A")
        if p == "hour":
            return str(now.hour)
        if p == "minute":
            return str(now.minute)
        if p == "timestamp":
            return str(int(now.timestamp()))
        return {"speech": now.strftime("%A, %B %d, %Y at %I:%M %p")}

    @tool("get_weather", "Check the weather for a city (or your default location).")
    async def get_weather(city: str = ""):
        loc = (city or ctx.config.resolve("skills.weather_location") or "").strip()
        url = f"https://wttr.in/{loc.replace(' ', '%20')}?format=j1" if loc else "https://wttr.in/?format=j1"
        try:
            r = requests.get(url, timeout=15)
            r.raise_for_status()
            data = r.json()
            cur = data["current_condition"][0]
            desc = cur["weatherDesc"][0]["value"]
            temp_c = cur["temp_C"]
            feels = cur["FeelsLikeC"]
            hum = cur["humidity"]
            wind = f"{cur['windspeedKmph']} km/h"
            area = (data.get("nearest_area") or [{}])[0].get("areaName", [{}])[0].get("value", loc or "your area")
            return {"speech": f"It's {desc} in {area}, {temp_c} degrees, feels like {feels}. "
                              f"Humidity {hum} percent, wind {wind}."}
        except requests.RequestException as exc:
            return f"Could not reach the weather service: {exc}"

    @tool("system_status", "Get system health: CPU, memory and disk usage, battery, uptime, running processes.")
    async def system_status(include_processes: bool = False):
        out = {}
        out["cpu_percent"] = psutil.cpu_percent(interval=0.3)
        mem = psutil.virtual_memory()
        out["memory_percent"] = round(mem.percent, 1)
        out["memory_free_gb"] = round(mem.available / 1e9, 1)
        disk = {}
        for part in psutil.disk_partitions():
            try:
                u = psutil.disk_usage(part.mountpoint)
                disk[part.mountpoint] = {"free_gb": round(u.free / 1e9, 1), "percent": round(u.percent, 1)}
            except (PermissionError, OSError):
                continue
        out["disk"] = disk
        bat = psutil.sensors_battery()
        if bat:
            out["battery_percent"] = int(bat.percent)
            out["battery_plugged"] = bool(bat.power_plugged)
        out["uptime_hours"] = round((time_() - psutil.boot_time()) / 3600, 1)
        if include_processes:
            from jarvis.skills.util import process_list
            top = sorted(process_list(), key=lambda p: p["cpu"], reverse=True)[:5]
            out["top_processes"] = [f"{p['name']} {p['cpu']}%cpu {p['mem']}%mem" for p in top]
        return out

    @tool("get_foreground_app", "Find out which application window is currently focused/active on screen.")
    async def get_foreground_app():
        from jarvis.skills.util import foreground_window
        win = foreground_window()
        if not win:
            return "No visible window (desktop?)."
        proc = _owner_processes(win)
        return {"speech": f"The active window is {win}.", "note": {"window": win, "pid": proc}}

    @tool("list_processes", "List running processes, optionally matching a keyword filter.")
    async def list_processes(filter: str = ""):
        from jarvis.skills.util import process_list
        procs = process_list()
        if filter:
            procs = [p for p in procs if filter.lower() in p["name"].lower()]
        procs = procs[:15]
        return {"processes": procs}

    @tool("read_news", "Fetch the latest news headlines, optionally from a category.")
    async def read_news(category: str = "top"):
        feeds = {
            "top": "https://feeds.bbci.co.uk/news/rss.xml",
            "tech": "https://feeds.bbci.co.uk/news/technology/rss.xml",
            "world": "https://feeds.bbci.co.uk/news/world/rss.xml",
            "science": "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
        }
        url = feeds.get(category.lower(), feeds["top"])
        try:
            r = requests.get(url, timeout=15)
            root = ET.fromstring(r.content)
            items = [it for it in root.iter("item")][:8]
            titles = [(i.findtext("title") or "").strip() for i in items]
            return {"speech": "Here are the latest headlines: " + ". ".join(titles) + "."}
        except Exception as exc:
            return f"Coul'd not load news ({exc})"

    @tool("battery_status", "Check battery charge and whether the laptop is plugged in.")
    async def battery_status():
        bat = psutil.sensors_battery()
        if not bat:
            return "No battery detected (desktop?)."
        status = "plugged in" if bat.power_plugged else "on battery"
        return {"speech": f"Battery is at {int(bat.percent)} percent, {status}. "
                          f"About {_estimate(bat)} Remaining." if not bat.power_plugged
                          else f"Battery is charging at {int(bat.percent)} percent."}

    @tool("network_status", "Check network connectivity: online status and current IP.")
    async def network_status():
        online = ctx.brain.ping(timeout=2)
        try:
            ip = requests.get("https://api.ipify.org", timeout=5).text
        except requests.RequestException:
            ip = "unknown"
        return {"speech": f"Network is {'online' if online else 'offline'}, public IP {ip}."}

    reg.add(list_capabilities)
    reg.add(get_time); reg.add(get_weather); reg.add(system_status)
    reg.add(get_foreground_app); reg.add(list_processes)
    reg.add(read_news); reg.add(battery_status); reg.add(network_status)


def _estimate(bat) -> str:
    try:
        if bat.secsleft and bat.secsleft != psutil.POWER_TIME_UNLIMITED:
            mins = max(1, int(bat.secsleft // 60))
            return f"{mins} minutes"
    except (AttributeError, TypeError):
        pass
    return "some time"


def _owner_processes(win: str):
    try:
        import ctypes.util
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc = psutil.Process(pid.value)
        return proc.name()
    except Exception:
        return ""


def time_() -> float:
    import time
    return time.time()