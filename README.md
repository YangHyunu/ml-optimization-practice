# ML Optimization Practice

LLM 학습 및 추론 최적화 기법 실습

## 구조

```
ml-optimization-practice/
├── accelerate/          # Multi-GPU 분산 추론 (FSDP, Gradient Checkpointing)
├── ray/                 # 다중 모델 병렬 처리
├── deepspeed/           # ZeRO 기반 메모리 효율화
└── lora/                # LoRA 직접 구현
```

## 언제 무엇을 쓰나?

**단일 모델을 여러 GPU에 분산**
- Accelerate: `device_map="auto"`로 간단하게
- DeepSpeed: ZeRO로 optimizer states, gradients, parameters까지 분산

**여러 모델을 동시에 실행**
- Ray: 각 GPU에 다른 모델 할당, 앙상블 추론에 적합

**파인튜닝 시 메모리 절약**
- LoRA: 원본 가중치 freeze, 저랭크 행렬만 학습 (99% 파라미터 감소)

## 참고

- [HuggingFace Accelerate](https://huggingface.co/docs/accelerate)
- [DeepSpeed](https://www.deepspeed.ai/)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Ray](https://docs.ray.io/)
