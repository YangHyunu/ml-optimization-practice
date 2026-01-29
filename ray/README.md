# Ray

Ray를 사용한 다중 모델 병렬 처리

## Accelerate vs Ray

둘 다 분산 처리지만 용도가 다르다:

- **Accelerate**: 하나의 큰 모델을 여러 GPU에 나눠서 로드
- **Ray**: 여러 모델을 각각의 GPU에서 동시에 실행

예를 들어 Gemma 9B + Qwen 8B + Deepseek 7B를 앙상블한다면:
- Gemma 9B는 너무 커서 Accelerate로 2개 GPU에 분산
- Qwen과 Deepseek는 Ray로 각각 다른 GPU에서 병렬 추론

## 핵심 코드

```python
import ray

# 1. GPU 1개를 독점하는 원격 함수 정의
@ray.remote(num_gpus=1)
def run_inference_on_gpu(model_path, data):
    model = load_model(model_path)
    return model.predict(data)

# 2. Ray 초기화
ray.init(num_gpus=2)

# 3. 병렬 실행 (.remote()로 비동기 호출)
futures = [
    run_inference_on_gpu.remote("/path/model1", data),
    run_inference_on_gpu.remote("/path/model2", data)
]

# 4. 결과 대기
results = ray.get(futures)

# 5. 종료
ray.shutdown()
```

`@ray.remote(num_gpus=1)`가 핵심이다. 이 데코레이터가 붙은 함수는 GPU 1개를 독점한다. `.remote()`로 호출하면 비동기로 실행되고, `ray.get()`으로 결과를 기다린다.

## 주의할 점

Python 객체를 Ray worker에 직접 전달하면 문제가 생길 수 있다. 예를 들어 sklearn의 LabelEncoder:

```python
# 안 됨
@ray.remote(num_gpus=1)
def inference(model_path, data, label_encoder):  # LabelEncoder 직접 전달 X
    ...

# 됨
@ray.remote(num_gpus=1)
def inference(model_path, data, le_classes):  # classes_ 배열만 전달
    le = LabelEncoder()
    le.classes_ = le_classes  # worker에서 재구성
    ...
```

## 참고

- [Ray 공식 문서](https://docs.ray.io/)
