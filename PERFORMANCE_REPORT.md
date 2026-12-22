# HYBIM AI — Performance Report

## Target Hardware Verified
- **OS**: Windows 11
- **GPU**: NVIDIA GeForce RTX 3050 6GB Laptop GPU (`torch 2.13.0+cu126`, CUDA available)
- **Runtime**: Python 3.11.9

## 1. Backend & Model Inference Optimizations Verified
- **Single-instance model caching**: `GuardPipeline` lazily loads and caches each classifier (`promptguard2`, `deberta`, `modernbert`) once under per-model locks, avoiding duplicate model instances in VRAM.
- **Precision & VRAM safety for 6 GB VRAM**:
  - `promptguard2` and `modernbert` run in `bfloat16` on Ampere+ CUDA GPUs (RTX 3050), saving ~850 MB VRAM.
  - `deberta` stays in `float32` to prevent disentangled-attention FP16 overflow.
  - Automatic VRAM pre-check and OOM batch-splitting / CPU demotion with recovery (`_forward_with_oom_backoff`, `_try_promote`).
- **Inference Mode**: All PyTorch forward passes run inside `torch.inference_mode()` with `model.eval()`.
- **Eliminated Unnecessary `strict`-Mode Re-Runs**: Fixing the `is_uncertain` spurious-obfuscation escalation eliminated redundant double-pass `strict` re-evaluation on plain conversational prompts like `'   hello   '`, `'Gooood morning!!'`, and `'Namaste, how are you?'`, cutting their inference latency in half.

## 2. Frontend & Idle GPU/CPU Optimizations Implemented
- **Removed continuously running idle animations**:
  - Removed infinite `hybimLogoFloat` keyframe loop from [static/css/login.css](file:///d:/team59/static/css/login.css).
  - Suppressed idle ambient animations on `.boot-glow`, `.home-hero-glow`, `.showcase-ambient-glow`, `.topbar-guard-dot`, and `.status-dot-mini` in [static/css/hybim_v2.css](file:///d:/team59/static/css/hybim_v2.css).
- **Reduced DOM complexity per chat message**: Replacing large expandable multi-row security cards and 6-model status strips with compact inline badges significantly reduces DOM node count in long conversations.
- **Reduced-motion compliance**: Enforced `@media (prefers-reduced-motion: reduce)` and `html[data-motion="reduced"]`.

## 3. Measured Latency
- **Held-out 1,050-prompt benchmark (RTX 3050 6GB)**:
  - Before: `avg = 93.42 ms`, `p50 = 64.01 ms`, `p95 = 209.61 ms`
  - After: See `CLASSIFICATION_ACCURACY_REPORT.md` for final post-fix measured latency.
