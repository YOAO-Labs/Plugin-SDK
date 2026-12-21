from __future__ import annotations

import pytest

from yoao_plugin_sdk.inference.runtime.uv_qualification import UvGpuQualification


class Memory:
    def __init__(self, samples):
        self.samples = iter(samples)

    def used_bytes(self):
        return next(self.samples) * 1024**2


@pytest.mark.parametrize(
    "samples",
    [
        [100, 100, 100],  # no device allocation
        [100, 200, 111],  # 89% recovered
        [100, 200, 100, 200, 300, 200],  # unstable unloaded memory
        [100, 200, 100, 100, 200, 150],  # second unload failed
    ],
)
def test_failed_model_unload_never_authorizes_a_cold_build(samples):
    qualification = UvGpuQualification(Memory(samples), {})
    with pytest.raises(RuntimeError, match="working set|unloaded"):
        qualification.verify_model("detector", object)
    assert not qualification.model_cycles


def test_model_unload_proof_is_per_model_and_per_process():
    samples = [100, 200, 110, 110, 210, 110]
    qualification = UvGpuQualification(Memory(samples), {})
    qualification.verify_model("detector", object)
    qualification.verify_model("detector", object)
    assert len(qualification.model_cycles["detector"]) == 2
    for target, key in (
        (qualification, "segmenter"),
        (UvGpuQualification(Memory(samples), {}), "detector"),
    ):
        with pytest.raises(ValueError, match="invalid model"):
            target.verify_model(key, lambda: int("invalid model"))
