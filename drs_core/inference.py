"""Shared YOLO device selection for ball, recovery, pose and zoom inference."""


class InferenceError(RuntimeError):
    pass


def add_device_argument(parser):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda:0", "0", "cuda"),
                        default="auto", help="YOLO inference device. Auto prefers CUDA.")


class InferenceDevice:
    def __init__(self, requested="auto"):
        self.requested = requested
        self.report = {"requested": requested, "models": {}}
        if requested == "cpu":
            self.device = "cpu"
            return
        import torch
        if torch.cuda.is_available():
            self.device = "cuda:0"
            self.report["gpu"] = torch.cuda.get_device_name(0)
        elif requested == "auto":
            self.device = "cpu"
            self.report["fallback"] = "CUDA unavailable"
        else:
            raise InferenceError(
                f"CUDA unavailable in PyTorch {torch.__version__}. Run setup_gpu.cmd and "
                r"use .venv-gpu\Scripts\python.exe, or select --device cpu.")


class YoloDetector:
    """Keep the same predict interface for all crops, including recovery passes."""
    def __init__(self, weights, runtime, role):
        self.runtime = runtime
        self.role = role
        self.weights = weights
        self._load()

    def _load(self):
        from ultralytics import YOLO
        self.model = YOLO(self.weights)
        self.device = self.runtime.device

    @property
    def names(self):
        return self.model.names

    def _predict(self, source, options):
        if self.device != self.runtime.device:
            self._load()
        results = self.model.predict(source, device=self.device, **options)
        if self.runtime.report["models"].get(self.role) != self.device:
            actual = str(self.model.predictor.device)
            if actual != self.device:
                raise InferenceError(f"Requested {self.device} for {self.role}, got {actual}")
            self.runtime.report["models"][self.role] = actual
            gpu = self.runtime.report.get("gpu", "") if actual.startswith("cuda") else ""
            print(f"[YOLO] {self.role} on {actual} {gpu}".rstrip(), flush=True)
        return results

    def predict(self, source, **options):
        try:
            return self._predict(source, options)
        except RuntimeError as exc:
            if self.device == "cpu" or isinstance(exc, InferenceError):
                raise
            message = str(exc).lower()
            if not any(word in message for word in ("cuda", "cudnn", "cublas", "out of memory")):
                raise
            if self.runtime.requested != "auto":
                raise InferenceError(f"GPU inference failed for {self.role}. {exc}") from exc
            self.runtime.report["fallback"] = str(exc).splitlines()[0]
        # Release the failed predictor and retry the same pixels on a fresh CPU model.
        print(f"[YOLO] Retrying on CPU. {self.runtime.report['fallback']}", flush=True)
        self.runtime.device = "cpu"
        self.model = None
        return self._predict(source, options)
