"""The Atlas engine."""
import os

# Atlas compiles integer-only Triton kernels, so floating-point fusion never
# applies. Adopt Triton's announced default before any module imports it,
# which also silences Triton 3.9's warning about the unset setting.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")
