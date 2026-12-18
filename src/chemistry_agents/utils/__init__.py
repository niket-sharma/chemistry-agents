from .data_processing import DataProcessor, MolecularDataset
from .evaluation import ModelEvaluator, MetricsCalculator

try:
    from .model_hub import ModelHub, get_chemistry_models, suggest_model_for_property, get_model_info
    _MODEL_HUB_AVAILABLE = True
except ImportError:
    _MODEL_HUB_AVAILABLE = False

# Import feature extractors from models
try:
    from ..models.molecular_predictor import MolecularFeatureExtractor
    _FEATURE_EXTRACTOR_AVAILABLE = True
except ImportError:
    _FEATURE_EXTRACTOR_AVAILABLE = False

try:
    from ..models.transformer_model import SMILESProcessor
    _SMILES_PROCESSOR_AVAILABLE = True
except ImportError:
    _SMILES_PROCESSOR_AVAILABLE = False

__all__ = [
    "DataProcessor",
    "MolecularDataset",
    "ModelEvaluator",
    "MetricsCalculator",
]

if _MODEL_HUB_AVAILABLE:
    __all__.extend([
        "ModelHub",
        "get_chemistry_models",
        "suggest_model_for_property",
        "get_model_info",
    ])

if _FEATURE_EXTRACTOR_AVAILABLE:
    __all__.append("MolecularFeatureExtractor")

if _SMILES_PROCESSOR_AVAILABLE:
    __all__.append("SMILESProcessor")