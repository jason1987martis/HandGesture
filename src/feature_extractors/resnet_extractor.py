import cv2
import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image
from typing import Tuple


class ResNet18Extractor:
    def __init__(self, input_size: Tuple[int, int] = (224, 224), device: str = None):
        self.input_size = input_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.model.fc = torch.nn.Identity()
        self.model.eval().to(self.device)
        self.transform = transforms.Compose(
            [
                transforms.Resize(self.input_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def _prepare(self, image: np.ndarray) -> torch.Tensor:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        return self.transform(pil_img).unsqueeze(0).to(self.device)

    def extract(self, image: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = self._prepare(image)
            feats = self.model(tensor).cpu().numpy()
        return feats.squeeze()
