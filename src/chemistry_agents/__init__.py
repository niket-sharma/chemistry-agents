"""
Chemistry Agents: AI-powered molecular property prediction and analysis
CPU-optimized with API integration support
"""

__version__ = "2.0.0"
__author__ = "Chemistry Agents Team"

import logging
import sys

_logger = logging.getLogger(__name__)

# Core models and agents
try:
    from .models import MolecularPropertyPredictor
    _MODELS_AVAILABLE = True
except ImportError as e:
    _logger.debug("Some models unavailable due to missing dependencies: %s", e)
    _MODELS_AVAILABLE = False

from .agents import PropertyPredictionAgent, SolubilityAgent, ToxicityAgent, DrugDiscoveryAgent, UnitOperationsAgent

# Import LLM Agent (may require additional dependencies)
try:
    from .agents.chemistry_llm_agent import ChemistryLLMAgent
    _LLM_AGENT_AVAILABLE = True
except ImportError:
    _LLM_AGENT_AVAILABLE = False
from .agents.base_agent import AgentConfig
from .agents.unit_operations_agent import UnitOperationConfig

try:
    from .utils import MolecularFeatureExtractor
    _FEATURE_EXTRACTOR_AVAILABLE = True
except ImportError:
    _FEATURE_EXTRACTOR_AVAILABLE = False

try:
    from .utils import SMILESProcessor
    _SMILES_PROCESSOR_AVAILABLE = True
except ImportError:
    _SMILES_PROCESSOR_AVAILABLE = False

# API Integration (optional)
try:
    from .utils.api_integration import (
        get_api_model, 
        setup_cloud_training, 
        show_free_alternatives,
        HuggingFaceInferenceAPI
    )
    _API_AVAILABLE = True
except ImportError:
    _API_AVAILABLE = False

__all__ = [
    "PropertyPredictionAgent",
    "SolubilityAgent",
    "ToxicityAgent",
    "DrugDiscoveryAgent",
    "UnitOperationsAgent",
    "AgentConfig",
    "UnitOperationConfig",
]

if _FEATURE_EXTRACTOR_AVAILABLE:
    __all__.append("MolecularFeatureExtractor")

if _SMILES_PROCESSOR_AVAILABLE:
    __all__.append("SMILESProcessor")

# Add LLM Agent if available
if _LLM_AGENT_AVAILABLE:
    __all__.append("ChemistryLLMAgent")

# Add models if available
if _MODELS_AVAILABLE:
    __all__.append("MolecularPropertyPredictor")

# Add API utilities if available
if _API_AVAILABLE:
    __all__.extend([
        "get_api_model",
        "setup_cloud_training", 
        "show_free_alternatives",
        "HuggingFaceInferenceAPI"
    ])

# CPU optimization status (logged at debug level to avoid polluting stdout)
if 'torch' in sys.modules:
    import torch
    if not torch.cuda.is_available():
        _logger.debug("Chemistry Agents: CPU mode enabled (see docs/CPU_OPTIMIZATION_GUIDE.md)")