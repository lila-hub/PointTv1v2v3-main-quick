"""PTv1 ScanNet：极短训练用于验证环境与数据（仅若干 iter，不做 val / 不做训后 precise test）。"""
_base_ = ["./semseg-pt-v1-0-base.py"]

epoch = 1
eval_epoch = 1

max_train_iters = 5

evaluate = False

batch_size = 4

enable_amp = False

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator"),
    dict(type="CheckpointSaver", save_freq=None),
]
