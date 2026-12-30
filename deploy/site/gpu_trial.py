"""Prove that the kit's ONNX Runtime reads a plate on this server's GPU, before anything is replaced.

Usage: gpu_trial.py <folder that holds the new onnxruntime>
site.sh runs it in the API's folder, with the API's own interpreter and environment.

It goes through the app's own code, so it uses the app's device, shared GPU lock and memory check.
That a session lists CUDA does not say that anything ran there, so a second session counts where
each node of the model ran. Nothing is written but a profile in a temporary folder.
Exit status: 0 proven, 3 the card is busy (try again later), 1 anything else. A failure's last line
is `why=<reason>`.
"""

import collections
import json
import os
import re
import sys
import tempfile
import time
import traceback

CUDA = "CUDAExecutionProvider"


class NotProven(Exception):
    """The plate was not read on the GPU; the message is the reason."""


def cuda_libraries() -> str:
    """The CUDA libraries this process has loaded. `ldd` would miss those that torch loaded.

    Returns:
        Their file names.
    """
    try:
        with open("/proc/self/maps") as f:
            names = set(
                re.findall(r"/(lib(?:cu|nvrtc)[^/\s]*\.so[.\d]*)$", f.read(), re.M)
            )
    except OSError:
        names = set()
    return " ".join(sorted(names)) or "none"


def trial(new: str) -> None:
    """Read one drawn plate three times: as the app does, with a profile, and on the CPU.

    Args:
        new: folder that holds the new onnxruntime.

    Raises:
        NotProven: any of it did not happen on the GPU.
    """
    import main  # imports torch before ONNX Runtime, which needs the CUDA libraries torch loads
    import cv2
    import numpy as np
    import onnxruntime
    from fast_plate_ocr import LicensePlateRecognizer

    from utils.traffic_analysis import fpo_text_and_confidence

    where = os.path.realpath(onnxruntime.__file__)
    if not where.startswith(os.path.realpath(new) + os.sep):
        raise NotProven(
            f"the API loads ONNX Runtime from {where}, not from its package folder"
        )
    service, opts = main.traffic_service, main.opts
    if not service._fpo_wants_cuda:
        raise NotProven(
            f"the API uses the CPU here (device {opts.device}, FPO_DEVICE {opts.fpo_device})"
        )

    # No 0, O, 8 or B: a GPU and a CPU may round a close call differently.
    plate = np.full((60, 200, 3), 255, np.uint8)
    cv2.putText(
        plate, "51G34567", (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3
    )
    text, _ = service._ocr_plates_fpo(plate)
    if not str(service.fpo_device).startswith("cuda:"):
        raise NotProven(
            "the CUDA session did not start, so ONNX Runtime fell back to the CPU"
        )
    started = time.perf_counter()
    service._ocr_plates_fpo(plate)
    milliseconds = 1000 * (time.perf_counter() - started)
    service.unload_models()

    image = cv2.cvtColor(plate, cv2.COLOR_BGR2RGB)
    with tempfile.TemporaryDirectory() as folder:
        options = onnxruntime.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = os.path.join(folder, "plate")
        device = {"device_id": int(service.fpo_device.split(":")[1])}
        with service._gpu_admit("dual_fpo"):
            reader = LicensePlateRecognizer(
                opts.fpo_model, providers=[(CUDA, device)], sess_options=options
            )
        reader.run(image, return_confidence=True)
        with open(reader.model.end_profiling()) as f:
            events = json.load(f)
    ran_on = collections.Counter(
        e["args"]["provider"]
        for e in events
        if e.get("cat") == "Node" and e.get("args", {}).get("provider")
    )
    if not ran_on[CUDA]:
        raise NotProven(f"no part of the model ran on the GPU ({dict(ran_on)})")

    reader = LicensePlateRecognizer(opts.fpo_model, device="cpu")
    expected, _ = fpo_text_and_confidence(reader.run(image, return_confidence=True))
    if not text or text != expected:
        raise NotProven(f"the GPU read {text!r} where the CPU reads {expected!r}")
    print(
        f"ONNX Runtime {onnxruntime.__version__} read {text} on {service.fpo_device} "
        f"in {milliseconds:.1f} ms; model nodes run: {dict(ran_on)}"
    )


def run(new: str) -> int:
    """Run the trial and say how it ended.

    Args:
        new: folder that holds the new onnxruntime.

    Returns:
        The exit status.
    """
    # The new files come first, then the API's folder, where main.py finds its modules.
    sys.path[:1] = [new, os.getcwd()]
    # In this process, not in a child that exits when idle; nothing but the plate reader is loaded.
    os.environ.update(MODEL_IDLE_WORKER="0", MODEL_PRELOAD="false")
    try:
        trial(new)
        return 0
    except BaseException as e:
        if not isinstance(e, NotProven):
            traceback.print_exc()
        print("CUDA libraries loaded:", cuda_libraries())
        reason = str(e) if isinstance(e, NotProven) else f"{type(e).__name__}: {e}"
        print("why=" + " ".join(reason.split())[:300])
        # A lock file that cannot be opened raises GpuBusy too, and does not pass by itself.
        busy = type(e).__name__ == "GpuBusy" and "GPU startup lock" not in reason
        return 3 if busy else 1


if __name__ == "__main__":
    status = run(sys.argv[1])
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(
        status
    )  # an error while CUDA and ONNX Runtime shut down says nothing about the read
