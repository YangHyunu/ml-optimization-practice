# DeepSpeed

DeepSpeed ZeRO를 사용한 대규모 모델 학습

## 왜 DeepSpeed가 필요한가?
![alt text](image.png)
LLM 학습 시 GPU 메모리에는 모델 파라미터만 올라가는 게 아니다. 실제로는:

$$\text{GPU Memory} = \text{Parameters} + \text{Gradients} + \text{Optimizer States}$$

예를 들어 7B 모델을 fp16으로 학습한다고 하면:
- 모델 파라미터: $7B \times 2\text{bytes} = 14GB$
- Gradients: $7B \times 2\text{bytes} = 14GB$
- Optimizer States (AdamW): $7B \times 8\text{bytes} = 56GB$

**AdamW의 Optimizer States가 왜 이렇게 큰가?**

AdamW는 각 파라미터마다 2개의 상태를 저장한다:
- $m$ (1st moment, momentum): fp32로 저장 → 4bytes
- $v$ (2nd moment, variance): fp32로 저장 → 4bytes

AdamW 업데이트 수식:

$$m_t = \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t$$

$$v_t = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2$$

$$\theta_t = \theta_{t-1} - \eta \cdot \frac{m_t}{\sqrt{v_t} + \epsilon}$$

그래서 파라미터 하나당 $4 + 4 = 8\text{bytes}$가 추가로 필요하다.

**결론:** 7B 모델 학습에 $14 + 14 + 56 = $ **84GB** 필요. 단일 GPU로는 불가능.

![alt text](image-1.png)
## ZeRO (Zero Redundancy Optimizer)

ZeRO는 이 메모리를 여러 GPU에 분산시킨다.

### ZeRO-1: Optimizer States 분산

```
GPU 0: param 전체, grad 전체, optimizer states 1/N
GPU 1: param 전체, grad 전체, optimizer states 1/N
...
```

Optimizer states만 나눠 갖는다. 7B 모델 기준 $56GB \rightarrow 56/N$ GB로 줄어듦.

### ZeRO-2: + Gradients 분산

```
GPU 0: param 전체, grad 1/N, optimizer states 1/N
GPU 1: param 전체, grad 1/N, optimizer states 1/N
...
```

Gradients도 나눠 갖는다. 추가로 $14GB \rightarrow 14/N$ GB.

### ZeRO-3: + Parameters 분산

```
GPU 0: param 1/N, grad 1/N, optimizer states 1/N
GPU 1: param 1/N, grad 1/N, optimizer states 1/N
...
```

파라미터까지 나눈다. 필요할 때만 all-gather로 모은다.

**단점:** 통신 오버헤드가 크다. GPU 2-4개면 ZeRO-2가 더 빠를 수도 있다.

## 설정 파일 예시 (ds_config_zero3.json)

```json
{
    "bf16": {"enabled": true},
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {"device": "none"},
        "offload_param": {"device": "none"},
        "overlap_comm": true,
        "contiguous_gradients": true
    },
    "gradient_accumulation_steps": 8,
    "train_micro_batch_size_per_gpu": "auto"
}
```

### CPU Offload

메모리가 그래도 부족하면 CPU로 옮길 수 있다:

```json
"offload_optimizer": {"device": "cpu"},
"offload_param": {"device": "cpu"}
```

대신 속도가 10-30% 느려진다. GPU ↔ CPU 통신 때문.

## 실행 방법

```bash
accelerate launch \
    --config_file deepspeed_config.yaml \
    dpo_training.py \
    --model_name_or_path "meta-llama/Llama-3.1-8B" \
    --output_dir "./outputs"
```

## 참고

- [DeepSpeed ZeRO 논문](https://arxiv.org/abs/1910.02054)
- [DeepSpeed 공식 문서](https://www.deepspeed.ai/)
