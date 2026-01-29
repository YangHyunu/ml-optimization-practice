# LoRA (Low-Rank Adaptation)

LoRA를 라이브러리 없이 직접 구현해보기

## LoRA란?

대규모 모델을 적은 파라미터로 파인튜닝하는 기법. 원본 가중치 W를 freeze하고, 저랭크 행렬 BA만 학습한다.

```
W' = W + BA
(B: d_out × r, A: r × d_in)
```

실제로 12억개 파라미터 → 6만개로 99.99% 감소했다.

## 모델 구조 파악하기

LoRA를 적용하려면 먼저 모델 구조를 알아야 한다. PyTorch에서 모델 구조를 탐색하는 방법들:

```python
# 모델 전체 구조 출력
display(model)

# 방법 1: named_modules() - 모든 서브모듈을 계층적으로 순회
for name, module in model.named_modules():
    print(name, module)

# 방법 2: named_parameters() - 학습 가능한 파라미터만
for name, param in model.named_parameters():
    print(name, param.shape)

# 방법 3: named_children() - 직계 자식 모듈만
for name, child in model.named_children():
    print(name)
```

**차이점:**
- `named_modules()`: 모든 레벨의 모듈 포함 (가장 넓은 범위)
- `named_parameters()`: 학습 가능한 파라미터만 (가중치, 편향)
- `named_children()`: 바로 아래 자식 모듈만 (가장 좁은 범위)

Llama 모델의 경우 이렇게 생겼다:
```
LlamaForCausalLM
└── model (LlamaModel)
    └── layers (ModuleList)
        └── [0-15] LlamaDecoderLayer
            ├── self_attn
            │   ├── q_proj  ← 여기에 LoRA 적용
            │   ├── k_proj  ← 여기에 LoRA 적용
            │   ├── v_proj  ← 여기에 LoRA 적용
            │   └── o_proj
            └── mlp
                ├── gate_proj
                ├── up_proj
                └── down_proj
```

## LoRA Adapter 구현

```python
class LoRA_Adapter(nn.Module):
    def __init__(self, original_weight, r=8, alpha=8):
        super().__init__()
        d_out, d_in = original_weight.shape
        self.r = r
        self.alpha = alpha

        # 원본 가중치 freeze
        self.W = original_weight
        self.W.requires_grad = False

        # LoRA 파라미터
        self.A = nn.Parameter(torch.randn(r, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, r))  # 0으로 초기화!

    def forward(self, x):
        y = x @ self.W.T                          # 원본 출력
        delta = x @ self.A.T @ self.B.T           # LoRA delta
        return y + delta * (self.alpha / self.r)  # 스케일링
```

B를 0으로 초기화하는 이유: 학습 시작 시 delta=0이 되어 원본 모델과 동일하게 시작함.

## 모델에 LoRA 적용하기

핵심은 `getattr`/`setattr`로 특정 레이어를 LoRA Adapter로 교체하는 것:

```python
def wrap_lora_model(model, target_layers, target_layer_indices, r, alpha):
    # 모델 복사 및 전체 freeze
    lora_model = freeze_all(deepcopy(model))
    layers = lora_model.model.layers

    for idx in target_layer_indices:
        for target_module in target_layers:
            # 원본 모듈 가져오기
            original_module = getattr(layers[idx].self_attn, target_module)

            # LoRA 어댑터로 교체
            lora_adapter = LoRA_Adapter(
                original_module.weight,
                r=r,
                alpha=alpha
            )

            # 교체
            setattr(layers[idx].self_attn, target_module, lora_adapter)

    return lora_model
```

## 결과

```python
# 적용 전
Before LoRA: 1,235,814,400 trainable parameters

# 적용 후 (k_proj, v_proj에만 적용, r=4)
After LoRA: 61,440 trainable parameters

# 학습되는 파라미터 이름
model.layers.1.self_attn.k_proj.A
model.layers.1.self_attn.k_proj.B
model.layers.1.self_attn.v_proj.A
model.layers.1.self_attn.v_proj.B
...
```

## 참고

- 원본 논문: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- PEFT 라이브러리: https://github.com/huggingface/peft
