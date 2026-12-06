from pydantic import BaseModel, Field


class GatewayConfig(BaseModel):
    primary_provider: str = Field(default="gemini", description="Primary LLM provider")
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0)


def check_setup() -> GatewayConfig:
    return GatewayConfig()


if __name__ == "__main__":
    cfg = check_setup()
    print(f"Gateway ready: {cfg.model_dump_json()}")
