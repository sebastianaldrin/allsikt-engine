"""Configuration for Allsikt Engine — all environment-driven, no baked-in secrets."""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # ─── Database ───
    # Required — no default. The engine will not start without it.
    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL")
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # ─── LLM (OpenAI-compatible) ───
    # Per-shard keys let you spread rate limits across worker queues.
    LLM_API_KEYS = {
        1: os.getenv("LLM_API_KEY"),
        2: os.getenv("LLM_API_KEY_2", os.getenv("LLM_API_KEY")),
        3: os.getenv("LLM_API_KEY_3", os.getenv("LLM_API_KEY")),
        4: os.getenv("LLM_API_KEY_4", os.getenv("LLM_API_KEY")),
    }
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.together.xyz/v1")
    LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

    # Backwards-compat alias: some modules historically read TOGETHER_API_KEYS.
    TOGETHER_API_KEYS = LLM_API_KEYS

    # ─── App ───
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-change-me")
    DEBUG = os.getenv("DEBUG", "False").lower() in ("true", "1", "t")

    # ─── Editorial persona — injected into LLM scoring/summary prompts ───
    ENGINE_PERSONA = os.getenv(
        "ENGINE_PERSONA",
        "an engineering team that wants to know what changed in their stack today",
    )

    @staticmethod
    def init_app(app):
        pass


config = Config()

# Fail fast with a clear message rather than a confusing SQLAlchemy error.
if not config.SQLALCHEMY_DATABASE_URI:
    raise RuntimeError(
        "DATABASE_URL is not set. Copy .env.example to .env and configure it "
        "(e.g. postgresql://allsikt:changeme@localhost:5432/allsikt_engine)."
    )
