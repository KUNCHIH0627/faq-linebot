"""本機 embedding：用 ONNX Runtime 在「自己的機器」上跑小型開源模型，把文字變成語意向量。

不呼叫任何外部服務、不需要 API 金鑰、不需要連網（模型檔事先放在資料夾裡即可）。
和 Gemini 的差別：向量由開源模型產生，只有「最後整理答案」才需要 LLM。

模型資料夾要有：
  - tokenizer.json            切字規則
  - model_quantized.onnx 或 model.onnx   模型本體（放在資料夾裡，或資料夾底下的 onnx/ 裡都可以）
用法請看 README 的「本機 embedding」一節。
"""
import logging
import threading
from pathlib import Path

from ..core import config

logger = logging.getLogger("localembed")

_BATCH = 8


class LocalEmbedError(Exception):
    """本機 embedding 不能用（缺套件、缺模型檔、模型維度和設定不同…）。訊息會直接給使用者看。"""


def find_model_file(model_dir: Path, name: str = "") -> Path:
    """找 .onnx 檔：指定了檔名就用它；沒指定時優先用量化版（比較小、比較省記憶體）。"""
    for sub in (model_dir, model_dir / "onnx"):
        candidates = [name] if name else ["model_quantized.onnx", "model.onnx"]
        for c in candidates:
            if (sub / c).is_file():
                return sub / c
    raise LocalEmbedError(f"在 {model_dir} 找不到 {name or 'model_quantized.onnx / model.onnx'}（也找過 onnx 子資料夾）")


class LocalEmbedder:
    def __init__(self, model_dir: Path, onnx_name: str, query_prefix: str, doc_prefix: str,
                 max_len: int, threads: int, expected_dim: int):
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as e:
            raise LocalEmbedError(
                "缺少本機 embedding 需要的套件，請執行：pip install -r requirements-local.txt（" + str(e) + "）"
            ) from e
        self._np = np
        tok_path = model_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise LocalEmbedError(f"找不到 {tok_path}。請確認 LOCAL_EMBED_MODEL_DIR 指到正確的模型資料夾。")
        model_path = find_model_file(model_dir, onnx_name)

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.enable_truncation(max_length=max_len)
        for pad in ("<pad>", "[PAD]"):
            pad_id = self.tokenizer.token_to_id(pad)
            if pad_id is not None:
                self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad)
                break
        else:
            self.tokenizer.enable_padding()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.model_name = f"local:{model_dir.name}"
        self._lock = threading.Lock()

        probe = self.embed(["測試"], "RETRIEVAL_QUERY")[0]
        self.dim = len(probe)
        if expected_dim and self.dim != expected_dim:
            raise LocalEmbedError(
                f"這個模型輸出 {self.dim} 維，但 .env 設定是 LOCAL_EMBED_DIM={expected_dim}。請把 LOCAL_EMBED_DIM 改成 {self.dim}。"
            )
        logger.info("本機 embedding 已載入：%s（%d 維，%s）", self.model_name, self.dim, model_path.name)

    def _run(self, texts: list[str]) -> list[list[float]]:
        np = self._np
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        out = self.session.run(None, {k: v for k, v in feed.items() if k in self.input_names})[0]
        if out.ndim == 3:  # (句子數, 字數, 維度)：對「有字的位置」取平均（mean pooling）
            m = mask[:, :, None].astype(out.dtype)
            out = (out * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        out = out / np.clip(norm, 1e-12, None)  # 長度正規化後，內積就是 cosine
        return out.astype(float).tolist()

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        """task：RETRIEVAL_QUERY（學生的問題）加 query 前綴；其他（教材段落）加 passage 前綴。"""
        prefix = self.query_prefix if task == "RETRIEVAL_QUERY" else self.doc_prefix
        result: list[list[float]] = []
        with self._lock:
            for i in range(0, len(texts), _BATCH):
                result.extend(self._run([prefix + t for t in texts[i : i + _BATCH]]))
        return result


_cache: dict[tuple, LocalEmbedder] = {}
_cache_lock = threading.Lock()


def get_embedder() -> LocalEmbedder:
    """取得（第一次會載入）模型。載入一次後留在記憶體，之後每次提問都直接用。"""
    key = (str(config.local_embed_dir()), config.local_embed_file(), config.local_embed_query_prefix(),
           config.local_embed_doc_prefix(), config.local_embed_max_len(), config.local_embed_dim())
    with _cache_lock:
        emb = _cache.get(key)
        if emb is None:
            emb = LocalEmbedder(
                config.local_embed_dir(), config.local_embed_file(), config.local_embed_query_prefix(),
                config.local_embed_doc_prefix(), config.local_embed_max_len(), config.local_embed_threads(),
                config.local_embed_dim(),
            )
            _cache[key] = emb
        return emb
