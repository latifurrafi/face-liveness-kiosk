"""Face detection (classical and deep), 5-point alignment and identity embeddings."""
import cv2
import numpy as np

from src.common import MODELS, SFACE, YUNET

ARCFACE = MODELS / "arcface_w600k_r50.onnx"
# Where ArcFace-family models expect the eyes, nose tip and mouth corners in a 112x112 crop.
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


class YuNet:
    """Deep detector. Returns rows of x, y, w, h, 5 landmarks (right eye first), score."""
    name = "YuNet (deep)"

    def __init__(self, min_score=0.6, max_side=640):
        self.net = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), min_score)
        self.max_side = max_side

    def __call__(self, image):
        h, w = image.shape[:2]
        r = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(image, (max(1, round(w * r)), max(1, round(h * r))), interpolation=cv2.INTER_AREA) if r < 1 else image
        self.net.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.net.detect(small)
        if faces is None:
            return np.zeros((0, 15), np.float32)
        faces = faces.copy()
        faces[:, :14] /= r
        return faces


class Haar:
    """Classical detector (Viola-Jones cascade that ships with OpenCV). Boxes only, no landmarks."""
    name = "Haar cascade (classical)"

    def __init__(self, max_side=640):
        base = getattr(getattr(cv2, "data", None), "haarcascades", "")
        self.net = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        if self.net.empty():
            raise RuntimeError("Haar cascade file not found in this OpenCV build")
        self.max_side = max_side

    def __call__(self, image):
        h, w = image.shape[:2]
        r = min(1.0, self.max_side / max(h, w))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if r < 1:
            gray = cv2.resize(gray, (max(1, round(w * r)), max(1, round(h * r))), interpolation=cv2.INTER_AREA)
        boxes = self.net.detectMultiScale(cv2.equalizeHist(gray), 1.1, 5, minSize=(30, 30))
        return np.array(boxes, np.float32).reshape(-1, 4) / r


def largest(faces):
    return max(faces, key=lambda f: f[2] * f[3]) if len(faces) else None


def most_central(faces, shape):
    """The face nearest the picture's centre: LFW's labelled person is always the central one."""
    if not len(faces):
        return None
    centre = np.array([shape[1] / 2, shape[0] / 2])
    return min(faces, key=lambda f: np.linalg.norm(f[:2] + f[2:4] / 2 - centre) / max(f[2], 1))


def align(image, face):
    """Rotate, scale and shift so the 5 landmarks land on the template (similarity transform)."""
    matrix, _ = cv2.estimateAffinePartial2D(face[4:14].reshape(5, 2).astype(np.float32), TEMPLATE, method=cv2.LMEDS)
    if matrix is None:
        return crop_only(image, face)
    return cv2.warpAffine(image, matrix, (112, 112), borderValue=0)


def crop_only(image, face, scale=1.0):
    """The ablation: a plain square crop of the detected box, with no rotation or landmark use."""
    x, y, w, h = face[:4]
    side = max(w, h) * scale
    cx, cy = x + w / 2, y + h / 2
    matrix = np.array([[112 / side, 0, 56 - cx * 112 / side], [0, 112 / side, 56 - cy * 112 / side]], np.float32)
    return cv2.warpAffine(image, matrix, (112, 112), borderValue=0)


class ArcFace:
    """ResNet-50 trained with the ArcFace loss (InsightFace buffalo_l). 512 numbers per face."""
    name = "ArcFace R50"
    size = 512

    def __init__(self, threads=0):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(ARCFACE), options, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name

    def __call__(self, crops):
        x = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]).astype(np.float32)
        out = self.net.run(None, {self.input: ((x - 127.5) / 127.5).transpose(0, 3, 1, 2)})[0]
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class SFace:
    """MobileFaceNet-size model from OpenCV Zoo. 128 numbers per face."""
    name = "SFace"
    size = 128

    def __init__(self):
        self.net = cv2.FaceRecognizerSF.create(str(SFACE), "")

    def __call__(self, crops):
        out = np.concatenate([self.net.feature(c) for c in crops])
        return out / np.linalg.norm(out, axis=1, keepdims=True)
