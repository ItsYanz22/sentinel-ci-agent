"""Central SIE integration package (ONLY authorized wrapper for ``SIEClient``)."""

from sentinel.sie.client import (
    SIE_SERVERLESS_BASE_URL,
    GuardVerdict,
    SentinelSIE,
    SIECallRecord,
    SIEUnavailableError,
    check_required_sie_models,
    load_dotenv_safe,
)
from sentinel.sie.config import DEFAULT_MODELS_PATH, ModelsConfig, load_models_config
from sentinel.sie.doctor import DoctorCheckResult, run_doctor

__all__ = [
    "DEFAULT_MODELS_PATH",
    "SIE_SERVERLESS_BASE_URL",
    "DoctorCheckResult",
    "GuardVerdict",
    "ModelsConfig",
    "SIECallRecord",
    "SIEUnavailableError",
    "SentinelSIE",
    "check_required_sie_models",
    "load_dotenv_safe",
    "load_models_config",
    "run_doctor",
]
