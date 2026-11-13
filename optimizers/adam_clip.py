
from . import adamw
from .adamw import stats, plot

NAME = "adamw_clip"
DEFAULT_LRS = adamw.DEFAULT_LRS

def build(model, cfg, lr):
    return adamw.build(model, cfg, lr, clip=1.0)
