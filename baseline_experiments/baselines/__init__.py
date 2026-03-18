from .uniform_averaging import UniformAveraging
from .basic_ucb import BasicUCB
from .elo import BatchElo, OnlineElo
from .batch_sco import BatchSCO
from .alpha_rank_baseline import AlphaRankBaseline
from .copeland_dueling import CopelandDuelingBandits
from .mean_model_maxlot import MeanModelMaxLot

__all__ = [
    'UniformAveraging',
    'BasicUCB',
    'BatchElo',
    'OnlineElo',
    'BatchSCO',
    'AlphaRankBaseline',
    'CopelandDuelingBandits',
    'MeanModelMaxLot',
]
