"""
Ray를 사용한 다중 모델 병렬 추론
- 여러 모델을 각각 다른 GPU에서 동시에 추론
- Qwen3 8B + Deepseek Math 7B를 병렬로 실행

실행 방법:
    python parallel_inference.py

필요 라이브러리:
    pip install ray transformers torch
"""

import os
import torch
import pandas as pd
import numpy as np
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from sklearn.preprocessing import LabelEncoder
from scipy.special import softmax
from tqdm import tqdm
import ray

os.environ['TOKENIZERS_PARALLELISM'] = 'false'


# =========================================
# Ray Remote 함수 정의
# =========================================
# @ray.remote(num_gpus=1): 이 함수는 GPU 1개를 독점적으로 사용
@ray.remote(num_gpus=1)
def run_inference_on_gpu(
    model_path: str,
    test_data: pd.DataFrame,
    output_name: str,
    le_classes: np.ndarray,
    batch_size: int = 4,
    max_length: int = 256
):
    """
    단일 GPU에서 모델 추론 실행

    Args:
        model_path: 모델 경로
        test_data: 테스트 데이터프레임
        output_name: 출력 파일 이름
        le_classes: LabelEncoder의 classes_ 배열
        batch_size: 배치 크기
        max_length: 최대 토큰 길이

    Returns:
        완료 메시지
    """
    # LabelEncoder 재구성 (Ray worker에서는 직접 전달 불가)
    le_local = LabelEncoder()
    le_local.classes_ = le_classes

    # =========================================
    # 1. 모델 로드
    # =========================================
    # device_map="auto": Ray가 할당한 GPU에 자동 로드
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    # =========================================
    # 2. 데이터 준비
    # =========================================
    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    ds_test = Dataset.from_pandas(test_data[['text']])
    ds_test = ds_test.map(tokenize, batched=True, remove_columns=['text'])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True, return_tensors="pt")
    dataloader = DataLoader(ds_test, batch_size=batch_size, shuffle=False, collate_fn=data_collator)

    # =========================================
    # 3. 추론
    # =========================================
    device = next(model.parameters()).device
    all_logits = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"{output_name}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            all_logits.append(outputs.logits.float().cpu().numpy())

    # =========================================
    # 4. 결과 저장
    # =========================================
    predictions = np.concatenate(all_logits, axis=0)
    probs = softmax(predictions, axis=1)
    top_indices = np.argsort(-probs, axis=1)

    flat_indices = top_indices.flatten()
    decoded_labels = le_local.inverse_transform(flat_indices)
    top_labels = decoded_labels.reshape(top_indices.shape)

    # Top-3 예측 저장
    joined_preds = [" ".join(row[:3]) for row in top_labels]
    sub = pd.DataFrame({
        "row_id": test_data.row_id.values,
        "prediction": joined_preds
    })
    sub.to_csv(f"submission_{output_name}.csv", index=False)

    # 확률 저장 (앙상블용)
    prob_data = []
    for i in range(len(predictions)):
        prob_dict = {f"prob_{j}": probs[i, top_indices[i, j]] for j in range(25)}
        prob_dict['row_id'] = test_data.row_id.values[i]
        prob_dict['top_classes'] = " ".join(top_labels[i, :25])
        prob_data.append(prob_dict)

    prob_df = pd.DataFrame(prob_data)
    prob_df.to_csv(f"submission_{output_name}_probs.csv", index=False)

    # 메모리 정리
    del model, tokenizer
    torch.cuda.empty_cache()

    return f"{output_name} done"


def run_parallel_inference(
    model_paths: list,
    model_names: list,
    test_df: pd.DataFrame,
    label_encoder: LabelEncoder,
    num_gpus: int = 2
):
    """
    여러 모델을 병렬로 추론

    Args:
        model_paths: 모델 경로 리스트
        model_names: 모델 이름 리스트 (출력 파일명용)
        test_df: 테스트 데이터프레임
        label_encoder: LabelEncoder 객체
        num_gpus: 사용할 GPU 수
    """
    # =========================================
    # 1. Ray 초기화
    # =========================================
    ray.init(num_gpus=num_gpus)

    # =========================================
    # 2. 병렬 작업 시작
    # =========================================
    # .remote()로 호출하면 비동기로 실행됨
    futures = [
        run_inference_on_gpu.remote(
            model_path,
            test_df,
            model_name,
            label_encoder.classes_
        )
        for model_path, model_name in zip(model_paths, model_names)
    ]

    # =========================================
    # 3. 결과 대기
    # =========================================
    # ray.get()으로 모든 작업 완료 대기
    results = ray.get(futures)
    print("Completed!", results)

    # =========================================
    # 4. Ray 종료
    # =========================================
    ray.shutdown()


# =========================================
# 사용 예시
# =========================================
if __name__ == "__main__":
    # 예시 설정
    model_paths = [
        "/path/to/deepseek-math-7b",
        "/path/to/qwen3-8b"
    ]
    model_names = ["deepseek", "qwen3"]

    # 예시 데이터
    test_df = pd.DataFrame({
        'text': ["Example 1", "Example 2"],
        'row_id': [1, 2]
    })

    le = LabelEncoder()
    le.fit(["class_0", "class_1"])

    run_parallel_inference(
        model_paths=model_paths,
        model_names=model_names,
        test_df=test_df,
        label_encoder=le,
        num_gpus=2
    )
