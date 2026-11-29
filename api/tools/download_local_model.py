"""在「你自己的電腦」（能連到 huggingface.co 的那台）下載本機 embedding 要用的模型檔。

用法（在你的電腦，不是 VM）：
    pip install huggingface_hub
    python download_local_model.py                      # 預設 multilingual-e5-small
    python download_local_model.py --repo 別的/模型名稱    # 想換別的模型時

會在目前資料夾建立 models/<模型名稱>/，只抓需要的三種檔案：tokenizer.json、config.json、.onnx 模型。
抓完把整個 models/<模型名稱> 資料夾複製到 VM 的 C:\\faq-linebot\\api\\models\\ 底下。
這支程式不需要 Hugging Face 帳號。"""
import argparse
from pathlib import Path

DEFAULT_REPOS = ["Xenova/multilingual-e5-small", "intfloat/multilingual-e5-small"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", help="Hugging Face 上的模型名稱，例如 Xenova/multilingual-e5-small")
    ap.add_argument("--full", action="store_true", help="下載完整（未量化）版 model.onnx，檔案較大、需要較多記憶體")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    for repo in [args.repo] if args.repo else DEFAULT_REPOS:
        try:
            files = api.list_repo_files(repo)
        except Exception as e:  # noqa: BLE001
            print(f"[{repo}] 讀不到檔案清單：{e}")
            continue
        onnx_files = [f for f in files if f.endswith(".onnx")]
        print(f"[{repo}] 有這些 .onnx：{onnx_files or '（沒有）'}")
        if "tokenizer.json" not in files or not onnx_files:
            print("  → 缺 tokenizer.json 或 .onnx，換下一個")
            continue
        pick = None
        order = ["onnx/model.onnx", "model.onnx"] if args.full else ["onnx/model_quantized.onnx", "model_quantized.onnx", "onnx/model_int8.onnx"]
        for name in order:
            if name in files:
                pick = name
                break
        if not pick:
            pick = onnx_files[0]
            print(f"  找不到想要的版本，改用 {pick}")
        out = Path("models") / repo.split("/")[-1]
        out.mkdir(parents=True, exist_ok=True)
        for f in ["tokenizer.json", "config.json", pick]:
            if f in files:
                path = hf_hub_download(repo, f, local_dir=out)
                print(f"  ✔ {f}  ({Path(path).stat().st_size / 1e6:.0f} MB)")
        print(f"\n完成：{out.resolve()}\n把這個資料夾複製到 VM 的 api\\models\\ 底下，並在 .env 設定：")
        print(f"  EMBEDDING_PROVIDER=local\n  LOCAL_EMBED_MODEL_DIR=models/{out.name}\n  LOCAL_EMBED_DIM=（384；若換了別的模型，請依該模型的維度）")
        return
    raise SystemExit("沒有成功下載。請把上面印出的訊息貼給我。")


if __name__ == "__main__":
    main()
