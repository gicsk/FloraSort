# PyInstaller spec: one folder (onedir), two executables sharing _internal.
#   FloraSort.exe  window app (pywebview / WebView2)
#   florasort-cli.exe           console CLI (identify, selftest, ...)
# torch is NOT bundled: BioCLIP runs in a separate Python (managed runtime or the user's own).
import os
import sys

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, '..'))
SRC = os.path.join(ROOT, 'src')
sys.path.insert(0, SRC)  # collect_submodules imports the package in this process: src must be on sys.path
APP_MODULES = collect_submodules('florasort')
assert any(m.endswith('.api_review') for m in APP_MODULES), 'florasort submodules not found'


def tree(src, dest):
    """(file, folder) pairs for a directory, without __pycache__ or stray build output."""
    out = []
    for dirpath, dirnames, files in os.walk(src):
        dirnames[:] = [d for d in dirnames if d != '__pycache__']
        rel = os.path.relpath(dirpath, src)
        for f in files:
            if f.endswith(('.pyc', '.pyo')):
                continue
            out.append((os.path.join(dirpath, f), os.path.normpath(os.path.join(dest, rel))))
    return out


datas = (tree(os.path.join(SRC, 'florasort', 'ui'), 'florasort/ui')
         + tree(os.path.join(SRC, 'florasort', 'resources'), 'florasort/resources')
         + tree(os.path.join(SRC, 'pbi_worker'), 'pbi_worker')   # data only: run by an external Python
         + [(os.path.join(ROOT, 'data_bundled', 'wcvp.sqlite'), 'data'),
            (os.path.join(ROOT, 'LICENSE'), '.'),
            (os.path.join(ROOT, 'THIRD_PARTY_NOTICES.md'), '.')])

a = Analysis(
    [os.path.join(SRC, 'florasort', '__main__.py')],
    pathex=[SRC],
    datas=datas,
    hiddenimports=APP_MODULES + [
        'webview.platforms.edgechromium', 'webview.platforms.winforms',
        'clr_loader', 'pythonnet', 'pillow_heif', 'bottle', 'openpyxl'],
    excludes=['torch', 'torchvision', 'open_clip', 'timm', 'pandas', 'scipy', 'matplotlib', 'IPython',
              'pytest', 'PyQt5', 'PyQt6', 'PySide6', 'numba', 'gensim', 'sklearn', 'cv2', 'pbi_worker'],
    noarchive=False,
)
pyz = PYZ(a.pure)
common = dict(exclude_binaries=True, upx=False, icon=os.path.join(SPECPATH, 'icon.ico'),
              version=os.path.join(SPECPATH, 'version_info.txt'))
gui = EXE(pyz, a.scripts, [], name='FloraSort', console=False, **common)
cli = EXE(pyz, a.scripts, [], name='florasort-cli', console=True, **common)
coll = COLLECT(gui, cli, a.binaries, a.datas, upx=False, name='FloraSort')
