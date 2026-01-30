# Accelerate

HuggingFace Accelerate를 사용한 분산 학습/추론

## Data Parallelism

### General Mechanism

1. Initialization
- 모델(파라미터)을 모든 GPU에 복제하고, 데이터셋을 미니배치 단위로 나누어 각 GPU에 할당

2. Forward Pass
- 각 GPU들은 할당받은 데이터에 대해 각 연산을 GPU단위의 병렬적으로 수행

3. Backward Pass
- 각 GPU에서 계산된 gradient를 하나의 최종 gradient로 합침
- 마스터 노드(DP)가 gradient를 병합 및 모델의 parameter를 업데이트 수행

### DP (Data Parallel)

- 마스터 노드가 GPU들의 logit, gradient 취합 및 loss 계산 등 혼자 떠맡음
- GPU들의 Gradient를 업데이트
- 마스터 노드에 부하가 와서 느려질 수 있음

### DDP (Distributed Data Parallel)

- 병목의 주요 원인인 마스터 노드를 없애고 각자 GPU가 스스로 모델을 업데이트
- 모델 업데이트에 필요한 값들만 서로 공유 (All-Reduce)

각각 계산한 loss를 바탕으로 각 GPU들이 서로 다른 `Local Gradient`를 계산하게 됨. 이때 AllReduce 연산(Average)을 사용하여 각 GPU들이 내놓은 Gradient를 동기화함.
- 이후 동기화된 Gradient로 각 GPU의 weights를 Update
- GPU간 통신 오버헤드가 1번으로 줄음

```
DDP:
GPU 0: 모델 전체, grad 전체 → all-reduce로 grad 동기화
GPU 1: 모델 전체, grad 전체
GPU 2: 모델 전체, grad 전체
```

**DDP 예제:** `ddp/` 폴더 참고
- `single_gpu.py`: 단일 GPU 학습 (301초)
- `multi_gpu.py`: DDP 학습 (175초) - 약 1.7배 빨라짐

### FSDP (Fully Sharded Data Parallel)

DDP의 문제: 각 GPU가 모델 전체를 들고 있음. 모델이 커지면 메모리 낭비.

FSDP는 모델 파라미터까지 샤딩한다:

```
FSDP:
GPU 0: 모델 1/N, grad 1/N
GPU 1: 모델 1/N, grad 1/N
GPU 2: 모델 1/N, grad 1/N
```

연산할 때만 all-gather로 파라미터를 모으고, 연산 끝나면 다시 버림.

**흐름:**
1. Forward 시 필요한 레이어의 파라미터를 all-gather로 모음
2. 연산 수행
3. 해당 파라미터 메모리에서 해제
4. 다음 레이어 반복
5. Backward도 동일하게

즉 DDP가 데이터만 병렬이라면, FSDP는 데이터 + 모델 병렬이다.

DeepSpeed ZeRO-3와 사실상 같은 개념. PyTorch 네이티브로 구현한 게 FSDP.

**정리:**
- DP → DDP: 마스터 노드 병목 해결 (all-reduce)
- DDP → FSDP: 메모리 낭비 해결 (파라미터 샤딩)

## Gradient Checkpointing

FSDP 외에 메모리 절약하는 또 다른 방법.

- 학습 중 중간 계산 결과(activation)를 저장하지 않음
- backward pass에서 필요할 때 다시 계산
- 메모리 ↓, 계산량 ↑ (trade-off)

```python
model.gradient_checkpointing_enable()
```

## 핵심 코드

```python
import accelerate

# 1. Accelerator 초기화
accelerator = accelerate.Accelerator(mixed_precision="fp16")

# 2. 모델 로드 시 자동 분산
model = AutoModelForSequenceClassification.from_pretrained(
    model_path,
    device_map="auto",  # GPU 메모리에 맞게 자동 분산
    torch_dtype=torch.float16
)

# 3. 모델/데이터로더 준비
model, dataloader = accelerator.prepare(model, dataloader)

# 4. 추론
with torch.no_grad():
    for batch in dataloader:
        outputs = model(**batch)
```

## 실행 방법

```bash
# 단일 GPU
python inference.py

# Multi-GPU (자동 감지)
accelerate launch inference.py

# GPU 수 지정
accelerate launch --num_processes 2 inference.py
```

## 참고

- [Accelerate 공식 문서](https://huggingface.co/docs/accelerate)
- [FSDP 튜토리얼](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
