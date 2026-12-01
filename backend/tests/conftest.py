"""曲线试比特性的测试夹具：SQLite + 全量建表 + 演示账号/种子数据 + TestClient。"""

import os
import sys
import tempfile
from pathlib import Path

# 确保 backend/ 在路径上（pytest.ini 的 pythonpath 已处理，这里兜底）。
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# 测试专用环境（必须在导入 src.config 之前设置；外部已提供则不覆盖）。
_TEST_DB = Path(tempfile.gettempdir()) / f"curve-trial-backend-{os.getpid()}.db"
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_TEST_DB}")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6379/0")
os.environ.setdefault("JWT_SECRET", "pytest-curve-trial-backend-secret-0123456789")
os.environ.setdefault("JWT_ISSUER", "curve-trial-backend-pytest")
os.environ.setdefault("SEED_DEMO", "false")
os.environ.setdefault("ARTIFACTS_DIR", str(Path(tempfile.gettempdir()) / "curve-trial-backend-artifacts"))
Path(os.environ["ARTIFACTS_DIR"]).mkdir(parents=True, exist_ok=True)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from migrations.bootstrap import migrate  # noqa: E402
from scripts.seed_demo import PASSWORD, seed  # noqa: E402
from src.config.settings import Session, engine  # noqa: E402
from src.main import app  # noqa: E402


@pytest.fixture(scope="session")
def bootstrap():
    migrate(engine)
    seed()
    yield {"password": PASSWORD}


@pytest.fixture()
def client(bootstrap):
    with TestClient(app) as test_client:
        yield test_client


def login(client, email, password=None):
    response = client.post(
        "/api/auth/login",
        json={"email": email, "password": password or PASSWORD},
    )
    assert response.status_code == 200, response.text
    return response.json()["token"]


@pytest.fixture()
def analyst_token(client):
    return login(client, "analyst@demo.local")


@pytest.fixture()
def viewer_token(client):
    return login(client, "viewer@demo.local")


@pytest.fixture()
def analyst_headers(analyst_token):
    return {"Authorization": f"Bearer {analyst_token}"}


@pytest.fixture()
def viewer_headers(viewer_token):
    return {"Authorization": f"Bearer {viewer_token}"}


@pytest.fixture()
def seed_dataset_id():
    from sqlalchemy import select

    from src.models.dataset import Dataset

    with Session() as db:
        dataset = db.scalar(select(Dataset).where(Dataset.name == "缆幕_缩比挂样织条_2026-11-29.csv"))
        assert dataset is not None
        return dataset.id
