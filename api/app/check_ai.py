"""檢查 Gemini 設定是否正確：  python -m app.check_ai
依序測試：金鑰＋embedding 模型、金鑰＋對話模型。哪一步失敗就會印出 Google 回的錯誤訊息
（最常見：模型名稱已經改了 → 到 Google AI Studio 查最新名稱，改 .env 的 GEMINI_MODEL / GEMINI_EMBED_MODEL）。"""
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from .core import config  # noqa: E402
from .services import ai  # noqa: E402


def main() -> None:
    provider = ai.get_provider()
    if not provider:
        raise SystemExit("沒有設定 GEMINI_API_KEY（或 SEARCH_MODE=keyword）。")
    print(f"embedding 模型：{config.embed_model_label()}（{config.embed_dim()} 維）")
    try:
        vec = provider.embed(["什麼是 JOIN？"], "RETRIEVAL_QUERY")[0]
        ok = len(vec) == config.embed_dim()
        print(f"  ✔ 成功，取得 {len(vec)} 維向量" + ("" if ok else f"（和設定的 {config.embed_dim()} 維不同，請檢查）"))
    except ai.AIError as e:
        print(f"  ✘ 失敗：{e}")
    print(f"對話模型：{config.gemini_chat_model()}")
    if not config.gemini_api_key():
        print("  （沒有設定 GEMINI_API_KEY，略過；回答會改成教材原文摘錄）")
        return
    try:
        print("  ✔ 成功，回答：", provider.generate("你是測試助手，用一句繁體中文回答。", "請說「連線成功」"))
    except ai.AIError as e:
        print(f"  ✘ 失敗：{e}")


if __name__ == "__main__":
    main()
