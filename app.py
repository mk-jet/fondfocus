from flask import Flask, render_template, request

from config import (
    BASE_DIR,
    DATASET_PATH,
    DEBUG,
    HOST,
    OLLAMA_MODEL,
    OLLAMA_URL,
    PORT,
    PRODUCT_NAME,
    USE_LLM,
)
from rag_engine import LocalRAGEngine

app = Flask(
    __name__,
    template_folder=f"{BASE_DIR}/templates",
    static_folder=f"{BASE_DIR}/static",
)

engine = LocalRAGEngine(
    dataset_path=DATASET_PATH,
    ollama_url=OLLAMA_URL,
    ollama_model=OLLAMA_MODEL,
    use_llm=USE_LLM,
)


@app.route("/", methods=["GET"])
def index():
    query = request.args.get("q", "").strip()
    mode = request.args.get("mode", "full").strip().lower()
    if mode not in {"full", "quick"}:
        mode = "full"

    result = None
    error = None

    if query:
        try:
            result = engine.ask(query=query, mode=mode)
        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        product_name=PRODUCT_NAME,
        query=query,
        mode=mode,
        result=result,
        error=error,
    )


if __name__ == "__main__":
    app.run(
        host=HOST,
        port=PORT,
        debug=DEBUG,
    )