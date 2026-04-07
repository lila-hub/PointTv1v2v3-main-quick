from .builder import build_model
from .default import DefaultSegmentor, DefaultClassifier

# Backbones
from .sparse_unet import *
from .point_transformer import *
from .point_transformer_v2 import *
from .point_transformer_v3 import *
from .stratified_transformer import *
from .spvcnn import *
try:
    from .octformer import *
except Exception:
    pass

# from .swin3d import *

# Semantic Segmentation
from .context_aware_classifier import *

# Instance Segmentation — 需要 pointgroup_ops，仅跑 PTv3 语义分割时可不导入
# from .point_group import *

# Pretraining
try:
    from .masked_scene_contrast import *
except Exception:
    pass
try:
    from .point_prompt_training import *
except Exception:
    pass
