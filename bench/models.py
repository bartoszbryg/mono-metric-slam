"""Depth and person models, at fixed versions."""
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
DEPTH_REVISION = "8078d68a9c75a972131914f6afd0c1723be0da7f"


class DepthModel:
    def __init__(self, device, half=True):
        self.device = torch.device(device)
        self.dtype = torch.float16 if half and self.device.type == "cuda" else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL, revision=DEPTH_REVISION)
        self.net = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL, revision=DEPTH_REVISION)
        self.net = self.net.to(self.device, self.dtype).eval()

    @torch.inference_mode()
    def __call__(self, rgb):
        """RGB uint8 image to depth in metres at the same size."""
        x = self.processor(images=rgb, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
        d = self.net(pixel_values=x).predicted_depth
        d = torch.nn.functional.interpolate(d[None].float(), rgb.shape[:2], mode="bilinear", align_corners=False)
        return d[0, 0].cpu().numpy()


class PersonDetector:
    def __init__(self, device, weights, conf=0.5):
        from ultralytics import YOLO, settings
        settings.update({"sync": False})
        self.yolo, self.device, self.conf = YOLO(str(weights)), device, conf

    def __call__(self, rgb):
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        b = self.yolo.predict(bgr, classes=[0], conf=self.conf, device=self.device, verbose=False)[0].boxes
        return b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
