from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

class Settings(BaseSettings):
    db_path:str = 'chat_messages.db'
    api_key:str|None = None
    # model_config：Pydantic 规定的模型配置属性。
    # SettingsConfigDict(...)：构造配置规则。
    model_config = SettingsConfigDict(
        env_file=BASE_DIR/'.env',
        env_file_encoding='utf-8'
    )
