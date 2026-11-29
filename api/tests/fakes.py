"""測試用的假 Gemini：不連網路，向量用「字元二連詞」雜湊算出來，字面有重疊的句子就會比較相似。"""
import math
import zlib

from app.services.ai import AIError


class FakeProvider:
    dim = 128

    def __init__(self):
        self.generated = "這是 AI 產生的回答"
        self.fail_embed = False
        self.fail_generate = False
        self.calls = []  # (種類, 內容) 方便檢查「到底送了什麼給 AI」

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        t = "".join(text.lower().split())
        for i in range(len(t) - 1):
            v[zlib.crc32(t[i : i + 2].encode()) % self.dim] += 1.0  # crc32 每次執行結果一樣，測試才不會時好時壞
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed(self, texts, task):
        self.calls.append(("embed", task, list(texts)))
        if self.fail_embed:
            raise AIError("假的：embedding 失敗")
        return [self._vec(t) for t in texts]

    def generate(self, system, user):
        self.calls.append(("generate", system, user))
        if self.fail_generate:
            raise AIError("假的：生成失敗")
        return self.generated
