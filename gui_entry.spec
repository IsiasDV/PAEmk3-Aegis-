# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['C:/Users/conta/Documents/DayToDayProjects/Portable Artificial Employee Mark 3/aegis/gui_entry.py'],
    pathex=[],
    binaries=[],
    datas=[('C:/Users/conta/Documents/DayToDayProjects/Portable Artificial Employee Mark 3/aegis/.venv/Lib/site-packages/gpt4all', 'gpt4all')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='gui_entry',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
