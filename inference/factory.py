from inference.backend_base import BaseBackend
from inference.backends import CUDABackend, NPUBackend

def create_backend(backend_type: str, **kwargs) -> BaseBackend:
    """根据配置创建后端，StreamManager 通过这里实例化"""
    backends = {
        "cuda": CUDABackend,
        "npu":  NPUBackend,
    }
    cls = backends.get(backend_type)
    if cls is None:
        raise ValueError(f"未知后端: {backend_type}，可选: {list(backends)}")
    return cls(**kwargs)


if __name__ == "__main__":
    import cv2
    import glob
    backend:CUDABackend = create_backend("cuda", device="cuda:0")

    with backend: 
        backend.load("./models/v8s_belt_v4.pt")
        
        for img_path in glob.glob("images/*.jpg"):
            frame = cv2.imread(img_path)
            detections = backend.infer(frame)

            print(f"{img_path}: 检测到 {len(detections)} 个目标")
            print(detections)