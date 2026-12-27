from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

project_root = Path(SPECPATH).resolve().parent
frontend_dist = project_root / "frontend" / "dist"

if not (frontend_dist / "index.html").is_file():
    raise FileNotFoundError(f"Frontend build missing: {frontend_dist}")

webview_datas, webview_binaries, webview_hidden = collect_all("webview")
backend_hidden = collect_submodules("backend")

a = Analysis(
    [str(project_root / "desktop" / "launcher.py")],
    pathex=[str(project_root)],
    binaries=webview_binaries,
    datas=webview_datas + [(str(frontend_dist), "frontend/dist")],
    hiddenimports=webview_hidden + backend_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="INSIGHT-AI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="INSIGHT-AI",
)