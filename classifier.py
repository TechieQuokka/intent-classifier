"""
classifier.py
Qwen3-Embedding-8B-Q8_0 기반 의도 분류기
"""

import yaml
import numpy as np
from pathlib import Path
from llama_cpp import Llama

MODEL_PATH = str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-Embedding-8B-GGUF/blobs/d20ddc71e8a5c4344f2343481e242233a997dc5eaff442427a945836c97b4deb")
INTENTS_PATH = Path(__file__).parent / "intents.yaml"


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


class IntentClassifier:
    def __init__(self):
        print("🔧 모델 로딩 중...")
        self.model = Llama(
            model_path=MODEL_PATH,
            embedding=True,
            n_gpu_layers=-1,
            n_ctx=512,
            verbose=False,
        )
        self.intents = self._load_intents()
        self.intent_vecs = self._build_intent_vectors()
        print(f"✅ 준비 완료! ({len(self.intents)}개 의도 그룹 로드됨)\n")

    def _load_intents(self):
        with open(INTENTS_PATH, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data["intents"]

    def _build_intent_vectors(self):
        """각 의도 그룹의 예시 문장들을 평균 벡터로 변환"""
        print("📐 의도 벡터 빌드 중...")
        intent_vecs = {}
        for intent_name, intent_data in self.intents.items():
            examples = intent_data["examples"]
            vecs = [self.model.embed(ex) for ex in examples]
            # 예시 문장들의 평균 벡터를 그룹 대표 벡터로 사용
            intent_vecs[intent_name] = np.mean(vecs, axis=0)
        return intent_vecs

    def classify(self, query: str) -> list[dict]:
        """입력 문장과 각 의도 그룹의 유사도를 계산해 랭킹 반환"""
        query_vec = self.model.embed(query)

        results = []
        for intent_name, intent_vec in self.intent_vecs.items():
            score = cosine_similarity(query_vec, intent_vec)
            desc = self.intents[intent_name]["description"]
            results.append({
                "intent": intent_name,
                "description": desc,
                "score": score,
            })

        # 유사도 높은 순 정렬
        return sorted(results, key=lambda x: x["score"], reverse=True)
