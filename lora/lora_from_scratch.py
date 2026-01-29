"""
LoRA (Low-Rank Adaptation) 직접 구현
- 라이브러리 없이 PyTorch로 LoRA 구현
- Llama 모델에 적용하여 파라미터 효율적 파인튜닝

핵심 아이디어:
    W' = W + BA (where B: d_out x r, A: r x d_in)
    학습 파라미터: 기존 12억개 → 6만개로 감소!

필요 라이브러리:
    pip install torch transformers datasets
"""

import torch
import torch.nn as nn
import torch.optim as optim
from copy import deepcopy
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm.auto import tqdm


# =========================================
# 1. LoRA Adapter 구현
# =========================================
class LoRA_Adapter(nn.Module):
    """
    LoRA 어댑터 모듈

    원리:
        기존: y = xW^T
        LoRA: y = xW^T + x(BA)^T * (alpha/r)

        W: 원본 가중치 (freeze)
        A: r x d_in (학습)
        B: d_out x r (학습, 0으로 초기화)

    Args:
        original_weight: 원본 Linear layer의 가중치
        r: LoRA rank (낮을수록 파라미터 적음)
        alpha: 스케일링 factor
    """
    def __init__(self, original_weight, r=8, alpha=8):
        super().__init__()

        d_out, d_in = original_weight.shape
        self.r = r
        self.alpha = alpha

        # 원본 가중치 freeze
        self.W = original_weight
        self.W.requires_grad = False

        # LoRA 파라미터: A와 B
        # A: r x d_in (정규분포 초기화)
        # B: d_out x r (0 초기화 → 학습 시작 시 delta=0)
        self.A = nn.Parameter(torch.randn(r, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, r))
        self.reset_parameters()

    def reset_parameters(self):
        """가중치 초기화"""
        nn.init.zeros_(self.B)  # B를 0으로 → 초기에는 원본과 동일
        nn.init.normal_(self.A, mean=0, std=0.01)

    def forward(self, x):
        """
        Forward pass

        y = xW^T + x(A^T)(B^T) * (alpha/r)
        """
        # 원본 출력
        y = x @ self.W.T

        # LoRA delta: xA^T B^T
        delta = x @ self.A.T @ self.B.T

        # 스케일링 적용
        y_tilda = y + delta * (self.alpha / self.r)

        return y_tilda


# =========================================
# 2. 모델에 LoRA 적용
# =========================================
def freeze_all(model):
    """모든 파라미터 freeze"""
    for p in model.parameters():
        p.requires_grad = False
    return model


def wrap_lora_model(model, target_layers, target_layer_indices, r=8, alpha=8):
    """
    모델에 LoRA 적용

    Args:
        model: 원본 모델
        target_layers: LoRA 적용할 레이어 이름 리스트 (예: ['q_proj', 'v_proj'])
        target_layer_indices: LoRA 적용할 레이어 인덱스 리스트
        r: LoRA rank
        alpha: LoRA alpha

    Returns:
        LoRA가 적용된 모델
    """
    # 모델 복사 및 전체 freeze
    lora_model = freeze_all(deepcopy(model))
    layers = lora_model.model.layers

    for idx in target_layer_indices:
        for target_module in target_layers:
            # 원본 모듈 가져오기
            original_module = getattr(layers[idx].self_attn, target_module)

            print(f"Layer {idx}, {target_module}: {original_module.weight.shape}")

            # LoRA 어댑터로 교체
            lora_adapter = LoRA_Adapter(
                original_module.weight,
                r=r,
                alpha=alpha
            )

            # 교체
            setattr(layers[idx].self_attn, target_module, lora_adapter)

    return lora_model


# =========================================
# 3. 학습 예시
# =========================================
def count_trainable_params(model):
    """학습 가능한 파라미터 수 계산"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_trainable_params(model):
    """학습 가능한 파라미터 이름 출력"""
    print("Trainable parameters:")
    for name, p in model.named_parameters():
        if p.requires_grad:
            print(f"  {name}")


if __name__ == "__main__":
    # 모델 로드
    MODEL_NAME = "meta-llama/Llama-3.2-1B"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    print(f"Original model: {count_trainable_params(model):,} trainable params")

    # LoRA 적용
    # target_layers: k_proj, v_proj만 적용 (q_proj, o_proj도 가능)
    # target_layer_indices: 전체 레이어에 적용
    lora_model = wrap_lora_model(
        model,
        target_layers=['k_proj', 'v_proj'],
        target_layer_indices=list(range(len(model.model.layers))),
        r=4,
        alpha=8
    )

    print(f"LoRA model: {count_trainable_params(lora_model):,} trainable params")
    print_trainable_params(lora_model)

    # =========================================
    # 간단한 학습 루프 예시
    # =========================================
    """
    optimizer = optim.AdamW(lora_model.parameters(), lr=1e-4)
    lora_model.to('cuda')

    for batch in dataloader:
        outputs = lora_model(
            input_ids=batch['input_ids'].to('cuda'),
            labels=batch['labels'].to('cuda')
        )
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    """
