"""
DeepSpeed ZeRO-3를 사용한 DPO 학습
- ZeRO-3: 모델 파라미터, 그래디언트, 옵티마이저 상태를 GPU에 분산
- LoRA와 결합하여 메모리 효율적인 학습

실행 방법:
    accelerate launch --config_file deepspeed_config.yaml dpo_training.py \
        --model_name_or_path "meta-llama/Llama-3.1-8B-Instruct" \
        --dataset_name "your_dataset" \
        --output_dir "./outputs"

필요 라이브러리:
    pip install deepspeed accelerate transformers trl peft
"""

import os
import torch
from dataclasses import dataclass, field
from typing import Optional

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
)
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig


# =========================================
# 1. 스크립트 인자 정의
# =========================================
@dataclass
class ScriptArguments:
    model_name_or_path: str = field(
        metadata={"help": "모델 경로 또는 HuggingFace 모델명"}
    )
    dataset_name: str = field(
        default="your_dataset",
        metadata={"help": "데이터셋 이름"}
    )
    output_dir: str = field(
        default="./outputs/dpo_model",
        metadata={"help": "모델 저장 경로"}
    )
    # LoRA 설정
    lora_r: int = field(default=16, metadata={"help": "LoRA rank"})
    lora_alpha: int = field(default=32, metadata={"help": "LoRA alpha"})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout"})


# =========================================
# 2. 데이터 전처리 함수
# =========================================
def preprocess_dpo(examples):
    """
    DPO 데이터셋 전처리
    - prompt: 입력 프롬프트
    - chosen: 선호 응답
    - rejected: 비선호 응답
    """
    # 데이터셋에 맞게 수정 필요
    return {
        "prompt": examples["prompt"],
        "chosen": examples["chosen"],
        "rejected": examples["rejected"],
    }


# =========================================
# 3. 메인 함수
# =========================================
def main():
    # 인자 파싱
    parser = HfArgumentParser((ScriptArguments, DPOConfig))
    script_args, training_args = parser.parse_args_into_dataclasses()

    # wandb 로깅 (선택)
    training_args.report_to = ["wandb"]

    print("=" * 50)
    print("===== DPO 학습 시작 =====")
    print(f"모델: {script_args.model_name_or_path}")
    print(f"LoRA r={script_args.lora_r}, alpha={script_args.lora_alpha}")
    print("=" * 50)

    # =========================================
    # 4. 모델 로드
    # =========================================
    model = AutoModelForCausalLM.from_pretrained(
        script_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map=None  # DeepSpeed가 관리
    )
    model.config.use_cache = False  # gradient checkpointing과 충돌 방지

    tokenizer = AutoTokenizer.from_pretrained(
        script_args.model_name_or_path,
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # =========================================
    # 5. LoRA 설정
    # =========================================
    peft_config = LoraConfig(
        r=script_args.lora_r,
        lora_alpha=script_args.lora_alpha,
        lora_dropout=script_args.lora_dropout,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )

    # =========================================
    # 6. 데이터셋 로드
    # =========================================
    train_dataset = load_dataset(script_args.dataset_name, split="train")
    eval_dataset = load_dataset(script_args.dataset_name, split="validation")

    # 전처리
    train_dataset = train_dataset.map(
        preprocess_dpo,
        batched=True,
        remove_columns=train_dataset.column_names
    )
    eval_dataset = eval_dataset.map(
        preprocess_dpo,
        batched=True,
        remove_columns=eval_dataset.column_names
    )

    # =========================================
    # 7. DPO Trainer 설정 및 학습
    # =========================================
    dpo_trainer = DPOTrainer(
        model,
        ref_model=None,  # LoRA 사용 시 None (자동으로 freeze)
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # 학습 실행
    dpo_trainer.train()

    # 모델 저장
    dpo_trainer.save_model(training_args.output_dir)
    print(f"===== 모델 저장 완료: {training_args.output_dir} =====")


if __name__ == "__main__":
    main()
