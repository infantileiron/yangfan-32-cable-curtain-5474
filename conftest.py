"""仓库根 pytest 引导：保证从 /workspace 或 /workspace/backend 运行测试时，
``backend/`` 都在 ``sys.path`` 上，并为未显式提供的环境变量设置本地安全默认值。

评测方若通过环境变量或自己的 conftest 指定 MySQL/Redis，本文件的
``setdefault`` 不会覆盖。
"""

import os
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

_DEFAULT_DB = Path(tempfile.gettempdir()) / f"curve-trial-pytest-{os.getpid()}.db"
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_DEFAULT_DB}")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6379/0")
os.environ.setdefault("JWT_SECRET", "pytest-curve-trial-local-secret-0123456789abcdef")
os.environ.setdefault("JWT_ISSUER", "curve-trial-pytest")
os.environ.setdefault("SEED_DEMO", "false")
os.environ.setdefault("ARTIFACTS_DIR", str(Path(tempfile.gettempdir()) / "curve-trial-artifacts"))
Path(os.environ["ARTIFACTS_DIR"]).mkdir(parents=True, exist_ok=True)
