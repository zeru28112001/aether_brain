from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    env: str = "dev"
    host: str = "127.0.0.1"
    port: int = 8000

    # LLM (MLX-LM local runtime)
    model_provider: str = "mlx"
    model_id: str = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    ollama_base_url: str = "http://127.0.0.1:11434"
    model_max_tokens: int = 512
    model_temperature: float = 0.2
    lora_adapter_path: str = ""

    # Memory / DB
    database_url: str = "postgresql+psycopg://aether:aether@localhost:5432/aether"
    memory_backend: str = "auto"  # auto|postgres|memory|disabled
    memory_top_k: int = 5
    memory_vector_enabled: bool = True
    embedding_provider: str = "auto"  # auto|hash|sentence-transformers
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 256

    # MCP worker
    mcp_worker_url: str = ""
    mcp_auth_token: str = ""
    mcp_timeout_s: float = 10.0

    # Background runtime
    runtime_enabled: bool = True
    jobs_db_path: str = ".data/aether_jobs.sqlite3"
    job_poll_interval_s: float = 2.0
    job_max_attempts: int = 3

    model_config = SettingsConfigDict(
        env_prefix="AETHER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
