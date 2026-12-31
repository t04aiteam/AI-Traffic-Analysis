"""PaddleOCR goes on the GPU only when Paddle itself can use it, whatever torch says.

uv.lock installs the CPU build of paddlepaddle, so on a GPU server torch has CUDA and Paddle
has not. The service asked for `gpu:0` there; paddlex switched to the CPU, turned oneDNN on in
spite of enable_mkldnn=False, and PP-OCRv6 crashed (box 222, 2026-12-31). Failure modes covered:
1. Paddle is the CPU build, or sees no such GPU: PaddleOCR gets `cpu`, and the log says so once.
2. Paddle has CUDA: PaddleOCR gets the configured `gpu:N`, behind the GPU lock and memory check.
3. PaddleOCR on the CPU waits for the GPU lock, or is refused because the card is full.
4. paddlex as installed turns oneDNN on for the device the service asks for.
"""

import fcntl
import logging
import os
import sys
import types
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from utils.gpu_admission import GpuBusy
from utils.traffic_analysis import TrafficAnalysisService

CROP = np.zeros((32, 96, 3), np.uint8)
ENGINES = ["paddle", "ppv6", "fpo"]  # with fpo, PaddleOCR is the second reader (dual_ppocr)


class Server:
    """A machine where torch sees CUDA, with a Paddle of our choice and a full or free card."""

    def __init__(self, tmp_path: Path, patch: pytest.MonkeyPatch) -> None:
        self.devices: list = []
        self.lock = tmp_path / "gpu.lock"
        self._patch = patch
        self._smi = tmp_path / "nvidia-smi"
        patch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
        patch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        patch.setattr("torch.cuda.is_available", lambda: True)
        patch.setenv("GPU_LOCK_PATH", str(self.lock))
        patch.setenv("GPU_LOCK_WAIT_SECONDS", "0")
        patch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=self._ocr))
        self.free_mib(100_000)

    def _ocr(self, **kw: object) -> types.SimpleNamespace:
        self.devices.append(kw["device"])
        return types.SimpleNamespace(predict=lambda input: [])  # noqa: A006

    def paddle(self, built_with_cuda: bool, gpus: int) -> None:
        """Install a Paddle.

        Args:
            built_with_cuda: whether it is the GPU build.
            gpus: cards it sees.
        """
        cuda = types.SimpleNamespace(device_count=lambda: gpus, empty_cache=lambda: None)
        device = types.SimpleNamespace(is_compiled_with_cuda=lambda: built_with_cuda, cuda=cuda)
        self._patch.setitem(sys.modules, "paddle", types.SimpleNamespace(device=device))

    def free_mib(self, mib: int) -> None:
        """Set the free memory nvidia-smi reports.

        Args:
            mib: MiB free.
        """
        self._smi.write_text(f"#!/bin/sh\necho {mib}\n")
        self._smi.chmod(0o755)

    def reader(self, engine: str, device: str = "cuda:1") -> Callable[[], object]:
        """The service's PaddleOCR read; the model loads on the first call.

        Args:
            engine: OCR_ENGINE.
            device: ALPR_DEVICE.

        Returns:
            A function that reads one crop.
        """
        svc = TrafficAnalysisService(types.SimpleNamespace(
            vehicle_weight="v.pt", plate_weight="p.pt", device=device, ocr_engine=engine, preload=False,
        ))
        if engine == "fpo":
            return lambda: svc._ocr_plates_ppocr(CROP)
        return lambda: svc.read_primary_ocr(CROP)


@pytest.fixture()
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Server:
    """A server with a GPU that torch can use.

    Args:
        tmp_path: folder for a private GPU lock.
        monkeypatch: undoes the fakes.

    Returns:
        The server.
    """
    return Server(tmp_path, monkeypatch)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(("built", "gpus"), [(False, 0), (True, 0), (True, 1)])
def test_cpu_when_paddle_cannot_use_the_gpu(
    server: Server, caplog: pytest.LogCaptureFixture, engine: str, built: bool, gpus: int
) -> None:
    server.paddle(built, gpus)
    read = server.reader(engine)
    with caplog.at_level(logging.WARNING):
        read()
        read()
    assert server.devices == ["cpu"]
    said = [r.getMessage() for r in caplog.records if "PaddleOCR runs on the CPU" in r.getMessage()]
    assert len(said) == 1 and "cuda:1" in said[0]


@pytest.mark.parametrize("engine", ENGINES)
def test_the_configured_gpu_when_paddle_has_cuda(server: Server, engine: str) -> None:
    server.paddle(True, 2)
    server.reader(engine)()
    assert server.devices == ["gpu:1"]
    assert server.lock.exists()


@pytest.mark.parametrize("engine", ENGINES)
def test_a_full_card_refuses_only_a_paddle_that_would_use_it(server: Server, engine: str) -> None:
    server.free_mib(10)
    server.paddle(True, 2)
    with pytest.raises(GpuBusy):
        server.reader(engine)()
    server.paddle(False, 0)
    server.reader(engine)()
    assert server.devices == ["cpu"]


@pytest.mark.parametrize("engine", ENGINES)
def test_paddle_on_the_cpu_does_not_wait_for_another_services_load(server: Server, engine: str) -> None:
    with server.lock.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        server.paddle(False, 0)
        server.reader(engine)()
    assert server.devices == ["cpu"]


def test_paddlex_keeps_onednn_off_for_the_device_we_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The installed paddle, paddleocr and paddlex decide here; only torch's answer is fake."""
    import paddle

    if paddle.device.is_compiled_with_cuda():
        pytest.skip("needs the CPU build of paddlepaddle, as uv.lock installs it")
    from paddleocr._common_args import parse_common_args, prepare_common_init_args
    from paddlex.inference.models.runners.paddle_static.config import pp_option

    # Not every CPU build has oneDNN (Apple silicon has none); the servers' x86_64 build does.
    monkeypatch.setattr(pp_option, "is_mkldnn_available", lambda: True)

    def run_mode(device: str) -> str:
        args = parse_common_args({"device": device, "enable_mkldnn": False}, default_enable_hpi=None)
        config = prepare_common_init_args("PP-OCRv6_medium_det", args)["engine_config"]["paddle_static"]
        option = pp_option.PaddlePredictorOption(**config)
        option.set_device(device)
        option.setdefault_by_model_name("PP-OCRv6_medium_det")
        return option.run_mode

    assert run_mode("gpu:0") == "mkldnn", "paddlex no longer turns oneDNN on; the reason for `cpu` is gone"
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    service = TrafficAnalysisService(types.SimpleNamespace(
        vehicle_weight="v.pt", plate_weight="p.pt", device="cuda:0", ocr_engine="none", preload=False,
    ))
    with mock.patch("paddleocr.PaddleOCR") as ocr:
        service._build_ppv6()
    assert run_mode(ocr.call_args.kwargs["device"]) == "paddle"
