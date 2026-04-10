import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PRODUCT_NAME = os.getenv("PRODUCT_NAME", "ФондФокус")

DATASET_PATH = os.getenv(
    "DATASET_PATH",
    "/Users/mk/PycharmProjects/VKR/prepared_laws/dataset.jsonl",
)

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://127.0.0.1:11434/api/generate",
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:7b-instruct",
)

USE_LLM = os.getenv("USE_LLM", "1") != "0"

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "5050"))
DEBUG = os.getenv("DEBUG", "1") != "0"