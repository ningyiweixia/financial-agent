from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from config import Settings
from main import create_app


def main() -> None:
    with TemporaryDirectory() as directory:
        settings = Settings(db_path=str(Path(directory) / "demo.db"))
        with TestClient(create_app(settings)) as client:
            response = client.post(
                "/bank/agent",
                json={"question": "我想办理借记卡开户，已经准备了身份证，还需要哪些材料？"},
            )
            response.raise_for_status()
            print(response.json())


if __name__ == "__main__":
    main()
