from pathlib import Path
import uuid
import qrcode
import cv2


def generate_qr_token() -> str:
    return str(uuid.uuid4())


def build_qr_image(token: str, output_path: Path) -> str:
    img = qrcode.make(token)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)
    return str(output_path)


def decode_qr_from_image(image_path: str) -> str:
    detector = cv2.QRCodeDetector()
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read QR image.")
    data, _, _ = detector.detectAndDecode(img)
    if not data:
        raise ValueError("No QR code could be decoded from the uploaded image.")
    return data.strip()
