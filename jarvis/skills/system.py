"""System control skills: launch apps, volume, power, window, screenshot."""
from __future__ import annotations

import ctypes
import os
import subprocess
import time
from pathlib import Path

import keyboard

from jarvis.skills import util
from jarvis.skills.base import tool
from jarvis.skills.registry import Context


def register(ctx: Context, reg) -> None:
    _CTX["dir"] = ctx.config.resolve("skills.screenshot_dir",
                                      "C:/Users/keval/OneDrive/Desktop/jarvis/jarvis/data")

    @tool("launch_app", "Launch an application like Chrome, Notepad, VSCode, a terminal, or any program name.")
    async def launch_app(app: str):
        exe = util.find_executable(app, ctx.config.skills.apps)
        import shutil
        if not exe:
            exe = shutil.which(app)
        if not exe:
            known = shutil.which("chrome") or ""
            return f"I couldn't find an app called {app}. You can give me full path or a name I know."
        util.run_detached([exe])
        time.sleep(0.4)
        return {"speech": f"Opening {app}."}

    @tool("run_command", "Run a system command or open a location (like explorer for a folder, start for a website).")
    async def run_command(command: str):
        if command.lower().startswith(("start ", "explorer ")):
            util.run_detached(command.split())
            return {"speech": "Done."}
        out, err = util.ps_run(command, timeout=20)
        return {"output": out or err or "no output"}

    @tool("set_volume", "Set the system volume to a percentage, or mute/unmute.")
    async def set_volume(percent: int = 50):
        pct = max(0, min(100, int(percent)))
        if pct == 0:
            return _mute()
        out, err = util.ps_run(
            f"$ErrorActionPreference='SilentlyContinue'; "
            f"Add-Type -TypeDefinition 'using System.Runtime.InteropServices; public class V {{ [DllImport(\"user32.dll\")] public static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, System.UIntPtr dwExtraInfo); }}'; "
            f"for($i=0;$i -lt 60;$i++){{[V]::keybd_event(0xAF,0,0,[UIntPtr]::Zero);[V]::keybd_event(0xAF,0,2,[UIntPtr]::Zero)}}".replace("60", str(max(20, pct // 2))),
            timeout=15)
        time.sleep(0.15)
        return {"speech": f"Volume set to about {pct} percent."}

    @tool("adjust_volume", "Turn the volume up or down a moderate step.")
    async def adjust_volume(direction: str = "up"):
        d = "volume up" if direction.lower() == "up" else "volume down"
        keyboard.press_and_release(d)
        return {"speech": f"Turning volume {direction}."}

    @tool("mute_audio", "Mute or unmute the system sound.")
    async def mute_audio(mute: bool = True):
        keyboard.press_and_release("volume mute")
        return {"speech": "Muted." if mute else "Unmuted."}

    @tool("get_volume_level", "Read the current system volume percentage.")
    async def get_volume_level():
        out, err = util.ps_run(
            "$ErrorActionPreference='SilentlyContinue';"
            "Add-Type -Namespace PA -Name Vol -MemberDefinition '[DllImport(\"winmm.dll\")] public static extern int waveOutGetVolume(IntPtr hwo, out uint dwVolume);';"
            "[uint32]$v=0; [PA.Vol]::waveOutGetVolume([IntPtr]::Zero,[ref]$v);"
            "(([int]($v -band 0xFFFF))*100/65535) -as [int]", timeout=10)
        try:
            pct = int(float(out))
        except (TypeError, ValueError):
            pct = -1
        return {"speech": f"System volume is about {pct} percent." if pct >= 0
                          else "I can't read the volume on this machine."}

    @tool("lock_screen", "Lock the Windows session immediately.")
    async def lock_screen():
        util.run_detached(["rundll32.exe", "user32.dll,LockWorkStation"])
        return {"speech": "Locking the screen."}

    @tool("sleep_pc", "Put the computer to sleep.")
    async def sleep_pc():
        util.run_detached(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"])
        return {"speech": "Good night."}

    @tool("shutdown_pc", "Shut down the computer. Requires a 15 second confirmation delay.")
    async def shutdown_pc():
        util.run_detached(["shutdown", "/s", "/t", "15"])
        return {"speech": "Shutting down in fifteen seconds. Say 'cancel shutdown' to abort."}

    @tool("cancel_shutdown", "Cancel a pending shutdown or restart.")
    async def cancel_shutdown():
        util.run_detached(["shutdown", "/a"])
        return {"speech": "Cancelled."}

    @tool("take_screenshot", "Capture the screen (or a window) and annotate what is visible.")
    async def take_screenshot(analyze: bool = True):
        scr = _screenshot_path()
        _capture(scr)
        if analyze and ctx.config.get_typed("llm.vision_enabled", True):
            desc = ctx.brain.describe_image(scr, "Describe what's on this screenshot briefly, as if narrating to a blind user.")
            return {"speech": f"Here's what's on screen: {desc}"}
        return {"speech": f"Screenshot saved to {scr}.", "note": {"path": str(scr)}}

    @tool("set_brightness", "Adjust screen brightness (works on laptops).")
    async def set_brightness(percent: int = 70):
        pct = max(0, min(100, int(percent)))
        out, err = util.ps_run(
            "$ErrorActionPreference='SilentlyContinue';"
            f"$m = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods;"
            f"$m.WmiSetBrightness(1, {pct})", timeout=15)
        if err and "Access" in err:
            return "I couldn't change brightness — I need administrator privileges for that."
        return {"speech": f"Brightness set to {pct} percent."}

    @tool("set_wallpaper", "Change the desktop wallpaper to an image file.")
    async def set_wallpaper(path: str):
        p = Path(path)
        if not p.exists():
            return f"No file at {p}."
        SPIF = 0x02 | 0x01  # SPIF_UPDATEINIFILE | SPIF_SENDCHANGE
        ctypes.windll.user32.SystemParametersInfoW(20, 0, str(p.resolve()), SPIF)
        return {"speech": "Wallpaper changed."}

    reg.add(launch_app); reg.add(run_command); reg.add(set_volume)
    reg.add(adjust_volume); reg.add(mute_audio); reg.add(get_volume_level)
    reg.add(lock_screen); reg.add(sleep_pc); reg.add(shutdown_pc)
    reg.add(cancel_shutdown); reg.add(take_screenshot)
    reg.add(set_brightness); reg.add(set_wallpaper)


def _mute():
    keyboard.press_and_release("volume mute")
    return {"speech": "Muted."}


def _screenshot_path() -> Path:
    d = Path(ctx_dir())
    d.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    return d / f"screenshot-{ts}.png"


_CTX = {}


def ctx_dir() -> str:
    return _CTX.get("dir", "C:/Users/keval/OneDrive/Desktop/jarvis/jarvis/data")


def _capture(path: Path) -> None:
    from PIL import ImageGrab
    ImageGrab.grab().save(path)