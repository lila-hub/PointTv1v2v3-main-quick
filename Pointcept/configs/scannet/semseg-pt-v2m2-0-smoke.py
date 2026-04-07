"""PTv2 ScanNet：极短训练用于验证环境与数据（仅若干 iter，不做 val / 不做训后 precise test）。"""
_base_ = ["./semseg-pt-v2m2-0-base.py"]

# 覆盖训练长度：与 default_setup 中 assert epoch % eval_epoch == 0 一致
epoch = 1
eval_epoch = 1

# 仅跑 N 次参数更新后退出（见 pointcept/engines/train.py DefaultTrainer.train）
max_train_iters = 5

evaluate = False

# 略减小 batch，便于在 10GB 级显存上跑通
batch_size = 4

# smoke 阶段关闭 AMP，避免个别 batch 在 fp16 下出现 NaN（与完整训练可再开 AMP）
enable_amp = False

# 去掉 PreciseEvaluator：否则会加载 model_best 并在全量 test 上推理，耗时长且首轮无 best 权重
hooks = [
    dict(type="CheckpointLoader"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator"),
    dict(type="CheckpointSaver", save_freq=None),
]
