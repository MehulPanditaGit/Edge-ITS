from abc import ABC, abstractmethod
from typing import Any

class InferenceRuntime(ABC):
    """
    Abstract base class for all Edge-ITS inference runtimes.
    Ensures PyTorch, ONNX CPU, and QNN implementations expose the same API.
    """
    
    @abstractmethod
    def load(self, model_path: str, **kwargs) -> None:
        """Load the model into the specified runtime memory."""
        pass

    @abstractmethod
    def warmup(self, num_frames: int = 1) -> None:
        """Run dummy inferences to initialize hardware/allocators."""
        pass

    @abstractmethod
    def infer(self, frame: Any) -> Any:
        """
        Execute inference on a single frame. 
        Returns raw output tensors to be processed by post-processing.
        """
        pass

    @abstractmethod
    def unload(self) -> None:
        """Release hardware resources."""
        pass

    @abstractmethod
    def metadata(self) -> dict:
        """Return runtime metadata (e.g., loaded device, precision)."""
        pass