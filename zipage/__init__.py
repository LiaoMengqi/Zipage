import os

# Triton 3.9 warns when this is unset; preserve the historical default
# (FP fusion enabled) and silence the startup warning.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

from zipage.llm import ZipLLM, NanoLLM
from zipage.sampling_params import SamplingParams
