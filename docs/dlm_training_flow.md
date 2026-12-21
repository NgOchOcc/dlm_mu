# TOFU DLM: SFT and unlearning

```bash
cd /Users/luungoc/Project/unlearning_dlm
GPUS=0,1,2,3,4,5,6,7
```

Model: `dream`, `llada`, `llada1.5`, `llada2.0`.

## SFT TOFU

```bash
EPOCHS=150 bash scripts/dlm/tofu/retain.sh <model> "$GPUS" <split>
```

`EPOCHS=50` sẽ lưu checkpoint vào folder có suffix `50epochs` (riêng Dream
`retain100` dùng `50_epochs`).

```bash
EPOCHS=150 bash scripts/dlm/tofu/retain.sh dream    "$GPUS" retain100
EPOCHS=150 bash scripts/dlm/tofu/retain.sh llada    "$GPUS" retain99
EPOCHS=150 bash scripts/dlm/tofu/retain.sh llada1.5 "$GPUS" retain95
EPOCHS=150 bash scripts/dlm/tofu/retain.sh llada2.0 "$GPUS" retain100
EPOCHS=150 bash scripts/dlm/tofu/retain.sh llada    "$GPUS" retain90
```

## TOFU unlearning

Mapping split:

| Forget | Retain |
|---|---|
| `forget10` | `retain90` |
| `forget05` | `retain95` |
| `forget01` | `retain99` |

```bash
bash scripts/dlm/tofu/unlearn.sh <model> "$GPUS" <forget-split> <method>
```

Nếu target SFT không phải 150 epoch, chọn đúng checkpoint bằng `SFT_EPOCHS`:

```bash
SFT_EPOCHS=50 bash scripts/dlm/tofu/unlearn.sh llada "$GPUS" forget10 GA
```

Baselines:

```bash
bash scripts/dlm/tofu/unlearn.sh llada "$GPUS" forget10 GA
FORGET_ONLY=0 bash scripts/dlm/tofu/unlearn.sh llada "$GPUS" forget10 GD
FORGET_ONLY=0 bash scripts/dlm/tofu/unlearn.sh llada "$GPUS" forget10 NPO
FORGET_ONLY=0 bash scripts/dlm/tofu/unlearn.sh llada "$GPUS" forget10 SimNPO
FORGET_ONLY=0 bash scripts/dlm/tofu/unlearn.sh llada "$GPUS" forget10 WGA
bash scripts/dlm/tofu/unlearn.sh llada "$GPUS" forget10 BST
FORGET_ONLY=0 bash scripts/dlm/tofu/unlearn.sh llada "$GPUS" forget10 MDU
```

Chạy nhiều baseline liên tiếp:

```bash
FORGET_ONLY=0 bash scripts/dlm/tofu/unlearn.sh \
  llada "$GPUS" forget10 GA,GD,NPO,SimNPO,WGA,BST,MDU
```

Selective Unlearning:

```bash
MODEL=llada GPUS="$GPUS" SPLIT=forget10 \
  BETA=1.0 PRESERVE_WEIGHT=1.0 \
  bash scripts/dlm/tofu/run_diru.sh
```

SDU với mask cache đã precompute:

```bash
MODEL=llada GPUS="$GPUS" SPLIT=forget10 \
  MASK_CACHE=/path/to/mask_cache.json \
  BETA=1.0 PRESERVE_WEIGHT=1.0 \
  bash scripts/dlm/tofu/run_sdu.sh
```

Thêm Hydra override ở cuối command, ví dụ:

```bash
FORGET_ONLY=0 bash scripts/dlm/tofu/unlearn.sh \
  dream "$GPUS" forget05 NPO \
  trainer.method_args.beta=0.1 trainer.args.learning_rate=1e-5
```

## Chạy SFT rồi unlearn automatically

```bash
bash scripts/dlm/tofu/run_pipeline.sh llada "$GPUS" forget10 GA
FORGET_ONLY=0 bash scripts/dlm/tofu/run_pipeline.sh dream "$GPUS" forget05 GD
FORGET_ONLY=0 bash scripts/dlm/tofu/run_pipeline.sh llada1.5 "$GPUS" forget01 NPO
```

Script tự dùng lại SFT checkpoint hiện có. Dùng `FORCE_SFT=1` để train lại.
Thêm `NO_EVAL=1` nếu chỉ muốn train mà không chạy evaluation sau đó.
Đổi epoch SFT bằng `SFT_EPOCHS=50`.
