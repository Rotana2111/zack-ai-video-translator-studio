# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for Zack AI Video Translator Studio v2.0.
Produces a complete standalone Windows 10/11 desktop application (no Python or source code needed).
Multi-GB AI model weights (VoxCPM2, Whisper) remain external in the user's cache and download on demand.
"""

import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

datas = [
    ("studio/web", "studio/web"),
]
binaries = []
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "scipy.special._cdflib",
    "sklearn.utils._typedefs",
    "sklearn.neighbors._partition_nodes",
    "soundfile",
    "soxr",
    "webview",
    "sqlite3",
    "multipart",
    "python_multipart",
    "httpx",
    "httpcore",
    "anyio",
    "starlette",
    "fastapi",
    "pydantic",
    "studio.compositing_engine",
]

# Collect core runtime packages & native extensions
for pkg in (
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "edge_tts",
    "librosa",
    "soundfile",
    "soxr",
    "webview",
    "clr_loader",
    "pythonnet",
    "deep_translator",
    "voxcpm",
    "speechbrain",
    "hyperpyyaml",
    "tokenizers",
    "huggingface_hub",
    "einops",
    "inflect",
    "addict",
    "wetext",
    "torchaudio",
    "pyrubberband",
):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

# Include transformers data files & key submodules cleanly without pulling test suites
try:
    datas += collect_data_files("transformers", include_py_files=False)
    hiddenimports += [
        "transformers",
        "transformers.models.qwen2",
        "transformers.models.llama",
        "transformers.models.audio_spectrogram_transformer",
        "transformers.models.wav2vec2",
        "transformers.generation",
    ]
except Exception:
    pass

# Bundle all delvewheel *.libs DLL dirs (e.g. soxr.libs) and NVIDIA CUDA runtime DLLs
_sp = Path(sys.prefix) / "Lib" / "site-packages"
for _libs_dir in _sp.glob("*.libs"):
    if _libs_dir.is_dir():
        for _dll in _libs_dir.glob("*.dll"):
            binaries.append((str(_dll), _libs_dir.name))
for _sub in (
    ("nvidia", "cublas", "bin"),
    ("nvidia", "cudnn", "bin"),
    ("nvidia", "cuda_nvrtc", "bin"),
    ("nvidia", "cuda_runtime", "bin"),
):
    _dir = _sp.joinpath(*_sub)
    if _dir.is_dir():
        _target = os.path.join(*_sub)
        for _dll in _dir.glob("*.dll"):
            binaries.append((str(_dll), _target))

block_cipher = None

a = Analysis(
    ["video_translator.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter.test",
        "pytest",
        "matplotlib",
        "IPython",
        "jupyter",
        "notebook",
        "sphinx",
        "tensorboard",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

icon_path = "studio/web/assets/app.ico" if os.path.exists("studio/web/assets/app.ico") else None

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ZackAIVideoTranslatorStudio",
    icon=icon_path,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # Clean native Windows Desktop App (no console window)
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ZackAIVideoTranslatorStudio",
)
