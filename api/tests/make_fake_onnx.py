"""產生一個假的 ONNX 小模型 + tokenizer（只供測試載入流程：字元雜湊→向量→平均）。"""
import numpy as np


def make(out: str) -> None:
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    from tokenizers import Tokenizer, models, pre_tokenizers
    V, D = 5000, 16
    # tokenizer：每個字一個 token（用 unicode 碼點 mod V 當 id 不行，改用 WordLevel 動態不可；用字元表）
    chars = [chr(c) for c in range(32, 127)] + [chr(c) for c in range(0x4e00, 0x4e00 + 3000)]
    vocab = {"<pad>": 0, "<unk>": 1}
    for i, c in enumerate(chars): vocab[c] = i + 2
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok.save(f"{out}/tokenizer.json")
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(len(vocab) + 5, D)).astype(np.float32)
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])
    mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "s"])
    y = helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["b", "s", D])
    g = helper.make_graph([helper.make_node("Gather", ["E", "input_ids"], ["last_hidden_state"], axis=0)],
                          "fake", [ids, mask], [y], [numpy_helper.from_array(emb, "E")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    onnx.save(m, f"{out}/model.onnx")
