"""Windowless Windows notification-area controller for the local QALT server."""
import ctypes as c
from ctypes import wintypes as w
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request
import webbrowser
import qalt_config


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
ICON = ROOT / "src/qalt.ico"
CONFIG = qalt_config.load()
HOST = CONFIG["host"] if CONFIG["host"] != "0.0.0.0" else "127.0.0.1"
PORT = CONFIG["port"]
SLEEP_MINUTES = CONFIG["idle_unload_min"] or 20
URL = f"http://{HOST}:{PORT}/"
MUTEX = r"Local\QALT_Tray_Singleton"
STARTUP = Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup/QALT.lnk"
WSCRIPT = Path(os.environ["SystemRoot"]) / "System32/wscript.exe"
LAUNCHER = ROOT / "qalt-tray.vbs"
HTTP = build_opener(ProxyHandler({}))
WM_TRAY, WM_TIMER, WM_CLOSE = 0x8001, 0x113, 0x10
NIM_ADD, NIM_MODIFY, NIM_DELETE = 0, 1, 2
OPEN, LOAD, UNLOAD, WAKE, SLEEP, START, LOGS, EXIT = range(1, 9)
user = c.WinDLL("user32", use_last_error=True)
kernel = c.WinDLL("kernel32", use_last_error=True)
shell = c.WinDLL("shell32", use_last_error=True)
WndProc = c.WINFUNCTYPE(w.LPARAM, w.HWND, w.UINT, w.WPARAM, w.LPARAM)


class WindowClass(c.Structure):
    _fields_ = [("style", w.UINT), ("proc", WndProc), ("clsExtra", c.c_int),
                ("wndExtra", c.c_int), ("instance", w.HINSTANCE), ("icon", w.HICON),
                ("cursor", w.HANDLE), ("background", w.HANDLE), ("menu", w.LPCWSTR),
                ("name", w.LPCWSTR)]


class NotifyIcon(c.Structure):
    # NOTIFYICONDATAW v2, including the complete 128-character tooltip.
    _fields_ = [("size", w.DWORD), ("hwnd", w.HWND), ("id", w.UINT), ("flags", w.UINT),
                ("message", w.UINT), ("icon", w.HICON), ("tip", w.WCHAR * 128),
                ("state", w.DWORD), ("mask", w.DWORD), ("info", w.WCHAR * 256),
                ("timeout", w.UINT), ("title", w.WCHAR * 64), ("infoFlags", w.DWORD)]


def bind(dll, name, result, *args):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = result, args
    return fn


bind(kernel, "CreateMutexW", w.HANDLE, w.LPVOID, w.BOOL, w.LPCWSTR)
bind(kernel, "CloseHandle", w.BOOL, w.HANDLE)
bind(kernel, "GetModuleHandleW", w.HINSTANCE, w.LPCWSTR)
bind(user, "LoadImageW", w.HANDLE, w.HINSTANCE, w.LPCWSTR, w.UINT, c.c_int, c.c_int, w.UINT)
bind(user, "RegisterClassW", w.ATOM, c.POINTER(WindowClass))
bind(user, "CreateWindowExW", w.HWND, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
     c.c_int, c.c_int, c.c_int, c.c_int, w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID)
bind(user, "DefWindowProcW", w.LPARAM, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
bind(user, "RegisterWindowMessageW", w.UINT, w.LPCWSTR)
bind(user, "FindWindowW", w.HWND, w.LPCWSTR, w.LPCWSTR)
bind(user, "SetTimer", w.WPARAM, w.HWND, w.WPARAM, w.UINT, w.LPVOID)
bind(user, "PostMessageW", w.BOOL, w.HWND, w.UINT, w.WPARAM, w.LPARAM)
bind(user, "CreatePopupMenu", w.HMENU)
bind(user, "AppendMenuW", w.BOOL, w.HMENU, w.UINT, w.WPARAM, w.LPCWSTR)
bind(user, "TrackPopupMenu", w.UINT, w.HMENU, w.UINT, c.c_int, c.c_int, c.c_int, w.HWND, w.LPVOID)
bind(user, "SetForegroundWindow", w.BOOL, w.HWND)
bind(user, "DestroyMenu", w.BOOL, w.HMENU)
bind(user, "DestroyIcon", w.BOOL, w.HICON)
bind(user, "DestroyWindow", w.BOOL, w.HWND)
bind(user, "MessageBoxW", c.c_int, w.HWND, w.LPCWSTR, w.LPCWSTR, w.UINT)
bind(shell, "Shell_NotifyIconW", w.BOOL, w.DWORD, c.POINTER(NotifyIcon))


def checked(value):
    if not value:
        raise c.WinError(c.get_last_error())
    return value


def toggle_startup(path):
    # WScript.Shell supplies the Windows shortcut writer. Never replace a foreign link.
    script = """
    $ErrorActionPreference = 'Stop'
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut($env:QALT_LINK)
    if (Test-Path -LiteralPath $env:QALT_LINK) {
        if (($link.TargetPath -ne $env:QALT_TARGET) -or ($link.Arguments -ne $env:QALT_ARGS)) {
            throw 'QALT.lnk already belongs to a different launcher.'
        }
        Remove-Item -LiteralPath $env:QALT_LINK
    } else {
        $link.TargetPath = $env:QALT_TARGET
        $link.Arguments = $env:QALT_ARGS
        $link.WorkingDirectory = $env:QALT_ROOT
        $link.IconLocation = $env:QALT_ICON
        $link.Save()
    }
    """
    env = dict(os.environ, QALT_LINK=str(path), QALT_TARGET=str(WSCRIPT), QALT_ARGS=f'"{LAUNCHER}"',
               QALT_ROOT=str(ROOT), QALT_ICON=str(ICON))
    result = subprocess.run([WSCRIPT.parent / "WindowsPowerShell/v1.0/powershell.exe",
                             "-NoProfile", "-NonInteractive", "-Command", script],
                            env=env, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[:400])


def api(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(URL+"api/"+path, data, {"Content-Type": "application/json"})
    try:
        with HTTP.open(req, timeout=60 if body is not None else 1.5) as response:
            return json.load(response)
    except HTTPError as exc:
        with exc:
            raise RuntimeError(json.load(exc)["error"]["message"]) from exc


def tooltip(engine):
    state = engine.get("state", "offline").upper()
    if state == "STANDBY":
        return "QALT — STANDBY (0 MiB)"
    if state == "IDLE":
        left = engine.get("idle_remaining_s")
        sleep = "" if left is None else f" · Sleep {math.ceil(left/60)}m"
        return f"QALT — IDLE ({engine['gpu_cache_mib']/1024:.1f} GB cache{sleep})"
    return "QALT — " + state


def popup(engine):
    menu = checked(user.CreatePopupMenu())
    state = engine.get("state")
    minutes = engine.get("idle_unload_min") or 0

    def item(command=0, label=None, enabled=True, tick=False):
        flags = 0x800 if not command else (0 if enabled else 1) | (8 if tick else 0)
        checked(user.AppendMenuW(menu, flags, command, label))

    item(OPEN, f"Open QALT Console ({HOST}:{PORT})")
    item()
    item(LOAD, "Load Model", state == "standby")
    item(UNLOAD, "Unload Model (Free VRAM)", state == "idle")
    item(WAKE, "Auto-Wake on API Request", bool(engine), engine.get("auto_load"))
    item(SLEEP, f"Idle Auto-Unload ({minutes or SLEEP_MINUTES:g} min)", bool(engine), minutes > 0)
    item()
    item(START, "Start with Windows (Auto-Start)", tick=STARTUP.is_file())
    item(LOGS, "Open Log Folder")
    item()
    item(EXIT, "Exit QALT")
    return menu


def port_open():
    with socket.socket() as sock:
        sock.settimeout(.5)
        return sock.connect_ex((HOST, PORT)) == 0


def launch():
    if port_open():
        raise RuntimeError(f"Port {PORT} is already in use. Stop the existing server before starting QALT Tray.")
    host = ROOT / "bin" / "QALT.exe"
    if not host.is_file():
        host = Path(sys.executable).with_name("python.exe")
    CACHE.mkdir(exist_ok=True)
    with (CACHE / "qalt-tray.log").open("wb") as log:
        return subprocess.Popen([str(host), "-u", str(ROOT / "src" / "server.py"),
                                 "--standby",
                                 "--auto-snapshot", "--exit-on-stdin-eof"], cwd=ROOT,
                                env=dict(os.environ, PYTHONUTF8="1"),
                                creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.PIPE,
                                stdout=log, stderr=subprocess.STDOUT)


class Tray:
    def __init__(self, child, test):
        self.child, self.test = child, test
        self.engine = {}
        self.failure = None
        self.last_open = 0
        self.taskbar = checked(user.RegisterWindowMessageW("TaskbarCreated"))
        self.callback = WndProc(self.dispatch)

    def refresh(self):
        if self.child.poll() is not None:
            raise RuntimeError("QALT stopped. See cache\\qalt-tray.log.")
        try:
            self.engine = api("status")["engine"]
        except OSError:
            self.engine = {}
        self.nid.tip = tooltip(self.engine)
        self.notify()

    def notify(self):
        # Explorer may start later at logon or restart while the server is running.
        if not user.FindWindowW("Shell_TrayWnd", None):
            return False
        if not shell.Shell_NotifyIconW(NIM_MODIFY, c.byref(self.nid)):
            checked(shell.Shell_NotifyIconW(NIM_ADD, c.byref(self.nid)))
        return True

    def select(self):
        self.refresh()
        menu = popup(self.engine)
        try:
            pos = w.POINT()
            checked(user.GetCursorPos(c.byref(pos)))
            user.SetForegroundWindow(self.hwnd)
            command = user.TrackPopupMenu(menu, 0x102, pos.x, pos.y, 0, self.hwnd, None)
            user.PostMessageW(self.hwnd, 0, 0, 0)
        finally:
            user.DestroyMenu(menu)
        self.execute(command)

    def execute(self, command):
        if command == EXIT:
            user.PostMessageW(self.hwnd, WM_CLOSE, 0, 0)
        elif command == OPEN:
            if time.monotonic() - self.last_open > user.GetDoubleClickTime()/1000:
                self.last_open = time.monotonic()
                webbrowser.open(URL)
        elif command == LOGS:
            os.startfile(CACHE)
        elif command == START:
            toggle_startup(STARTUP)
        elif command and self.child.poll() is None:
            if command == WAKE:
                api("config", {"auto_load": not self.engine["auto_load"]})
            elif command == SLEEP:
                api("config", {"idle_unload_min": 0 if self.engine["idle_unload_min"] else SLEEP_MINUTES})
            elif command in (LOAD, UNLOAD):
                api("model/load" if command == LOAD else "model/unload", {})
            self.refresh()

    def dispatch(self, hwnd, msg, wp, lp):
        try:
            if msg == WM_CLOSE:
                user.PostQuitMessage(0)
            elif msg == WM_TRAY:
                if lp in (0x202, 0x203):
                    self.execute(OPEN)
                elif lp == 0x205:
                    self.select()
            elif msg == self.taskbar:
                self.notify()
            elif msg == WM_TIMER:
                self.refresh()
                if self.test:
                    self.check()
            else:
                return user.DefWindowProcW(hwnd, msg, wp, lp)
        except Exception as exc:
            if self.test or self.child.poll() is not None:
                self.failure = exc
                user.PostQuitMessage(1)
            else:
                user.MessageBoxW(hwnd, str(exc), "QALT", 0x30)
        return 0

    def check(self):
        if not self.engine and time.monotonic() < self.deadline:
            return
        if any(self.engine.get(k) != CONFIG[k] for k in ("auto_load", "idle_unload_min")) or self.engine["state"] != "standby":
            raise RuntimeError("Tray standby defaults or startup failed")
        if not STARTUP.is_relative_to(os.environ["APPDATA"]) or STARTUP.parts[-2:] != ("Startup", "QALT.lnk"):
            raise RuntimeError("Unexpected Startup path")
        if not WSCRIPT.is_file() or not LAUNCHER.is_file():
            raise RuntimeError("Missing launcher")
        checked(user.DestroyMenu(popup(self.engine)))
        for action, key, expected in [(WAKE, "auto_load", not CONFIG["auto_load"]),
                                      (SLEEP, "idle_unload_min", 0 if CONFIG["idle_unload_min"] else SLEEP_MINUTES)]:
            self.execute(action)
            if self.engine[key] != expected:
                raise RuntimeError("Menu toggle failed")
        self.execute(EXIT)

    def run(self):
        instance = kernel.GetModuleHandleW(None)
        cls = WindowClass(proc=self.callback, instance=instance, name="QALT_Tray")
        checked(user.RegisterClassW(c.byref(cls)))
        self.hwnd = checked(user.CreateWindowExW(0, cls.name, "QALT", 0, 0, 0, 0, 0, None, None, instance, None))
        size = user.GetSystemMetrics(49)  # SM_CXSMICON
        icon = checked(user.LoadImageW(None, str(ICON), 1, size, size, 0x10))
        self.nid = NotifyIcon(c.sizeof(NotifyIcon), self.hwnd, 1, 7, WM_TRAY, icon, "QALT — Starting")
        try:
            if not self.notify() and self.test:
                print("SKIP shell registration: no Explorer taskbar on this desktop", flush=True)
            self.deadline = time.monotonic()+25
            checked(user.SetTimer(self.hwnd, 1, 300 if self.test else 3000, None))
            msg = w.MSG()
            while (result := user.GetMessageW(c.byref(msg), None, 0, 0)) > 0:
                user.TranslateMessage(c.byref(msg))
                user.DispatchMessageW(c.byref(msg))
            if result < 0:
                raise c.WinError()
            if self.failure:
                raise self.failure
        finally:
            shell.Shell_NotifyIconW(NIM_DELETE, c.byref(self.nid))
            user.DestroyIcon(icon)
            user.DestroyWindow(self.hwnd)


def main(test):
    handle = checked(kernel.CreateMutexW(None, False, MUTEX))
    try:
        if c.get_last_error() == 183:
            if test:
                raise RuntimeError("QALT Tray is already running")
            webbrowser.open(URL)
            return
        user.SetProcessDPIAware()
        child = launch()
        try:
            Tray(child, test).run()
        finally:
            child.stdin.close()  # EOF stops HTTP, cancels generation and joins the CUDA worker.
            code = child.wait()
            if code or port_open():
                raise RuntimeError(f"QALT exit {code}. Check port {PORT} and cache\\qalt-tray.log.")
        if test:
            print(f"PASS Win32 icon, menu, startup path, tray controls, EOF shutdown and port {PORT}")
    finally:
        kernel.CloseHandle(handle)


if __name__ == "__main__":
    testing = "--self-test" in sys.argv
    try:
        main(testing)
    except Exception as error:
        if not testing:
            user.MessageBoxW(None, str(error), "QALT", 0x10)
        elif sys.stderr:
            traceback.print_exc()
        sys.exit(1)
