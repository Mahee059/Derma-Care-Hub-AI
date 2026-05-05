from pydantic_settings import BaseSettings
from typing import List
import os


class Settings(BaseSettings):
    APP_NAME: str = "DermaCare AI Service"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Model config
    MODEL_PATH: str = os.path.join(os.path.dirname(__file__), "..", "models", "skin_model.pth")
    CONDITION_LABELS: List[str] = [
        "atopic_dermatitis",
        "basal_cell_carcinoma",
        "benign_keratosis",
        "fungal_infections",
        "melanocytic_nevi",
        "melanoma",
        "psoriasis",
        "seborrheic_keratoses",
        "warts_viral",
    ]
    NUM_CONDITIONS: int = 9
    CONFIDENCE_THRESHOLD: float = 0.5
    IMAGE_SIZE: int = 224

    # CORS
    ALLOWED_ORIGINS: List[str] = ["http://localhost:5173", "http://localhost:5000"]

    class Config:
        env_file = ".env"


settings = Settings()
