"""
Accelerate를 사용한 Multi-GPU 분산 추론
- Gemma-2 9B 모델을 여러 GPU에 분산하여 추론 속도 향상
- mixed_precision="fp16"으로 메모리 효율화

실행 방법:
    accelerate launch distributed_inference.py

필요 라이브러리:
    pip install accelerate transformers peft torch
"""

import os
import torch
import pandas as pd
import numpy as np
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from peft import PeftModel
from scipy.special import softmax
from tqdm import tqdm
import accelerate

os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def run_inference(
    model_path: str,
    base_model_path: str,
    test_df: pd.DataFrame,
    label_encoder,
    batch_size: int = 8,
    max_length: int = 256
):
    """
    Accelerate를 사용한 분산 추론

    Args:
        model_path: LoRA 어댑터 경로
        base_model_path: 베이스 모델 경로
        test_df: 테스트 데이터프레임 (text 컬럼 필요)
        label_encoder: sklearn LabelEncoder
        batch_size: 배치 크기
        max_length: 최대 토큰 길이

    Returns:
        probs: 예측 확률 배열
        top_labels: Top-k 라벨 배열
    """
    # =========================================
    # 1. Accelerator 초기화
    # =========================================
    # mixed_precision="fp16": 메모리 절약 + 속도 향상
    accelerator = accelerate.Accelerator(mixed_precision="fp16")
    device = accelerator.device

    n_classes = len(label_encoder.classes_)

    # =========================================
    # 2. 모델 로드 (device_map="auto"로 자동 분산)
    # =========================================
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path,
        num_labels=n_classes,
        torch_dtype=torch.float16,
        device_map="auto",  # GPU 메모리에 따라 자동 분산
    )

    # LoRA 어댑터 로드
    model = PeftModel.from_pretrained(model, model_path, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    # =========================================
    # 3. 데이터셋 준비
    # =========================================
    ds_test = Dataset.from_pandas(test_df[['text']])

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length
        )

    ds_test = ds_test.map(tokenize, batched=True, remove_columns=['text'])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    dataloader = DataLoader(
        ds_test,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=data_collator
    )

    # =========================================
    # 4. Accelerator로 모델/데이터로더 준비
    # =========================================
    # 이 단계에서 자동으로 분산 처리 설정됨
    model, dataloader = accelerator.prepare(model, dataloader)

    # =========================================
    # 5. 추론 실행
    # =========================================
    all_logits = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Inference"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            all_logits.append(outputs.logits.float().cpu().numpy())

    # =========================================
    # 6. 결과 후처리
    # =========================================
    predictions = np.concatenate(all_logits, axis=0)
    probs = softmax(predictions, axis=1)
    top_indices = np.argsort(-probs, axis=1)

    flat_indices = top_indices.flatten()
    decoded_labels = label_encoder.inverse_transform(flat_indices)
    top_labels = decoded_labels.reshape(top_indices.shape)

    return probs, top_labels


# =========================================
# 사용 예시
# =========================================
if __name__ == "__main__":
    from sklearn.preprocessing import LabelEncoder

    # 예시 데이터
    test_df = pd.DataFrame({
        'text': ["Example text 1", "Example text 2"]
    })

    le = LabelEncoder()
    le.fit(["class_0", "class_1", "class_2"])

    probs, labels = run_inference(
        model_path="/path/to/lora/adapter",
        base_model_path="/path/to/base/model",
        test_df=test_df,
        label_encoder=le,
        batch_size=4
    )

    print(f"Top predictions: {labels[:, :3]}")
