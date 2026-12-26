"""Semaglutid Projesi — Masaüstü Uygulaması Başlatıcısı.

Çift tıklandığında siyah terminal penceresi açmadan yerel sunucuyu başlatır ve
arayüzü adres çubuksuz, sade bir masaüstü uygulama penceresinde açar.
Pencere kapatıldığında arka plandaki sunucu da temiz şekilde kapanır.
"""
import ctypes
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

KOK = Path(__file__).resolve().parent
try:
    APP_DATA = Path(os.environ.get("LOCALAPPDATA", str(KOK))) / "SemaglutidProjesi"
    APP_DATA.mkdir(parents=True, exist_ok=True)
except OSError:
    APP_DATA = KOK / ".uygulama_verisi"
    APP_DATA.mkdir(parents=True, exist_ok=True)
LOG_DOSYASI = APP_DATA / "uygulama.log"

# pythonw.exe altında sys.stdout/sys.stderr None gelir; uvicorn ve torch hata vermesin diye dosyaya yönlendir
if sys.stdout is None or sys.stderr is None:
    _log_fh = open(LOG_DOSYASI, "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_fh
    if sys.stderr is None:
        sys.stderr = _log_fh

sys.path.insert(0, str(KOK))

HOST = "127.0.0.1"
PORT = 7860
URL = f"http://{HOST}:{PORT}"


def hata_goster(mesaj: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, mesaj, "Semaglutid Projesi", 0x10)
    except Exception:
        pass


def port_acik_mi(host: str = HOST, port: int = PORT) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


def tarayici_bul() -> str | None:
    adaylar = [
        os.path.join(os.environ.get("PROGRAMFILES(X86)", ""), r"Microsoft\Edge\Application\msedge.exe"),
        os.path.join(os.environ.get("PROGRAMFILES", ""), r"Microsoft\Edge\Application\msedge.exe"),
        os.path.join(os.environ.get("PROGRAMFILES", ""), r"Google\Chrome\Application\chrome.exe"),
        os.path.join(os.environ.get("PROGRAMFILES(X86)", ""), r"Google\Chrome\Application\chrome.exe"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), r"Google\Chrome\Application\chrome.exe"),
    ]
    for yol in adaylar:
        if yol and os.path.isfile(yol):
            return yol
    return shutil.which("msedge") or shutil.which("chrome")


def sunucuyu_baslat():
    import uvicorn
    import app as semaglutid_app

    config = uvicorn.Config(
        semaglutid_app.fastapi_app,
        host=HOST,
        port=PORT,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    return server


def main() -> None:
    server = None
    if not port_acik_mi():
        server = sunucuyu_baslat()
        hazir = False
        for _ in range(150):
            if port_acik_mi():
                hazir = True
                break
            time.sleep(0.15)
        if not hazir:
            hata_goster(f"Yerel sunucu başlatılamadı.\nAyrıntılar: {LOG_DOSYASI}")
            return

    tarayici = tarayici_bul()
    proc = None
    if tarayici:
        profil_klasoru = APP_DATA / "app_window"
        profil_klasoru.mkdir(parents=True, exist_ok=True)
        cmd = [
            tarayici,
            f"--app={URL}",
            f"--user-data-dir={profil_klasoru}",
            "--window-size=1380,880",
            "--no-first-run",
            "--no-default-browser-check",
        ]
        proc = subprocess.Popen(cmd)
    else:
        webbrowser.open(URL)

    # Edge tek-süreç devri yüzünden proc erken dönebilir; pencere açıkken /api/ping geldikçe sunucuyu canlı tut
    if server is not None:
        import app as semaglutid_app
        baslangic = time.time()
        semaglutid_app.LAST_PING = baslangic
        try:
            while True:
                time.sleep(2.0)
                now = time.time()
                proc_canli = (proc is not None) and (proc.poll() is None)
                ping_taze = (now - semaglutid_app.LAST_PING) < 25.0
                ilk_bekleme = (now - baslangic) < 45.0
                if not proc_canli and not ping_taze and not ilk_bekleme:
                    break
        except KeyboardInterrupt:
            pass
        server.should_exit = True
        time.sleep(0.3)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        with open(LOG_DOSYASI, "a", encoding="utf-8") as f:
            f.write("\n--- HATA ---\n")
            traceback.print_exc(file=f)
        hata_goster(f"Uygulama başlatılırken bir hata oluştu.\nLog: {LOG_DOSYASI}")
