import os
# pyrefly: ignore [missing-import]
import numpy as np
from PIL import Image, ImageDraw
import torch
import timm

from ultralytics import YOLO


class LeafClassifier(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "convnextv2_base.fcmae_ft_in22k_in1k",
            pretrained=False,
            num_classes=0
        )
        self.drop = torch.nn.Dropout(0.324)
        self.fc = torch.nn.Linear(
            self.backbone.num_features,
            9
        )

    def forward(self, image):
        features = self.backbone(image)
        features = self.drop(features)
        return self.fc(features)


class ModelManager:

    def __init__(self, models_dir: str):
        self.models_dir = models_dir

        self.classification_model = self._load_classification_model()
        self.object_detector = self._load_object_detector()

    def _load_classification_model(self):

        model_path = os.path.join(
            self.models_dir,
            "best_lemon_leaf_convnextv2 (1).pt"
        )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Classification model not found at {model_path}"
            )

        model = LeafClassifier()
        state_dict = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def _load_object_detector(self):

        model_path = os.path.join(
            self.models_dir,
            "best.pt"
        )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"YOLO model not found at {model_path}"
            )

        return YOLO(model_path)

    def preprocess_for_classification(
        self,
        image: Image.Image
    ) -> np.ndarray:

        image = image.convert("RGB")

        width, height = image.size
        scale = 224 / min(width, height)
        image = image.resize(
            (
                int(round(width * scale)),
                int(round(height * scale))
            ),
            Image.Resampling.BILINEAR
        )

        width, height = image.size
        left = (width - 224) // 2
        top = (height - 224) // 2
        image = image.crop(
            (left, top, left + 224, top + 224)
        )

        image_array = np.array(
            image,
            dtype=np.float32
        ) / 255.0

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )
        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )
        image_array = (image_array - mean) / std
        image_array = np.transpose(
            image_array,
            (2, 0, 1)
        )

        return np.expand_dims(
            image_array,
            axis=0
        )

    def classify(
        self,
        image: Image.Image
    ):

        input_tensor = self.preprocess_for_classification(
            image
        )

        input_tensor = torch.from_numpy(input_tensor)

        with torch.inference_mode():
            logits = self.classification_model(input_tensor)
            predictions = torch.softmax(
                logits,
                dim=1
            ).cpu().numpy()

        prediction = predictions[0]

        top_index = int(
            np.argmax(prediction)
        )

        confidence = float(
            prediction[top_index]
        )

        return (
            top_index,
            confidence,
            predictions.tolist()
        )

    def detect(
        self,
        image: Image.Image
    ):

        image = image.convert("RGB")

        results = self.object_detector(
            image,
            imgsz=640,
            verbose=False
        )

        detections = []

        if len(results) == 0:
            return detections

        result = results[0]

        if result.boxes is None:
            return detections

        for box in result.boxes:

            x1, y1, x2, y2 = (
                box.xyxy[0]
                .cpu()
                .numpy()
                .tolist()
            )

            conf = float(
                box.conf.item()
            )

            cls = int(
                box.cls.item()
            )

            class_name = self.object_detector.names.get(
                cls,
                f"Class {cls}"
            )

            detections.append(
                {
                    "class_id": cls,
                    "class_name": class_name,
                    "confidence": round(conf, 4),
                    "xmin": round(x1, 2),
                    "ymin": round(y1, 2),
                    "xmax": round(x2, 2),
                    "ymax": round(y2, 2)
                }
            )

        return detections

    def draw_disease_boxes(
        self,
        image: Image.Image,
        detections=None
    ):

        image = image.convert("RGB")

        if detections is None:
            detections = self.detect(image)

        output_image = image.copy()

        draw = ImageDraw.Draw(output_image)

        for det in detections:

            x1 = det["xmin"]
            y1 = det["ymin"]
            x2 = det["xmax"]
            y2 = det["ymax"]

            class_id = det["class_id"]

            confidence = det["confidence"]

            class_name = self.object_detector.names.get(
                class_id,
                f"Class {class_id}"
            )

            draw.rectangle(
                [(x1, y1), (x2, y2)],
                outline="red",
                width=5
            )

            label = (
                f"{class_name} "
                f"{confidence:.2f}"
            )

            draw.text(
                (x1, max(0, y1 - 20)),
                label,
                fill="red"
            )

        return output_image

    def get_class_label(
        self,
        label_index: int
    ) -> str:

        labels = [
            "Anthracnose",
            "Bacterial Blight",
            "Citrus Canker",
            "Curl Virus",
            "Deficiency Leaf",
            "Dry Leaf",
            "Healthy Leaf",
            "Sooty Mould",
            "Spider Mites"
        ]

        if 0 <= label_index < len(labels):
            return labels[label_index]

        return f"Class {label_index}"