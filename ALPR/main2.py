import os
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pytesseract
import gradio as gr
from ultralytics import YOLO

IMAGE_DIR = "dataset/images"
ANNOTATION_DIR = "dataset/annotations"
YOLO_LABEL_DIR = "labels"
os.makedirs(YOLO_LABEL_DIR, exist_ok=True)

def convert_voc_to_yolo(xml_file, image_path):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Could not read image: {image_path}")
        return

    h, w, _ = img.shape
    yolo_data = []

    for obj in root.findall('object'):
        bbox = obj.find('bndbox')
        xmin = int(bbox.find('xmin').text)
        ymin = int(bbox.find('ymin').text)
        xmax = int(bbox.find('xmax').text)
        ymax = int(bbox.find('ymax').text)

        x_center = ((xmin + xmax) / 2) / w
        y_center = ((ymin + ymax) / 2) / h
        width = (xmax - xmin) / w
        height = (ymax - ymin) / h

        yolo_data.append(f"0 {x_center} {y_center} {width} {height}")

    label_filename = os.path.basename(image_path).replace(".png", ".txt").replace(".jpg", ".txt")
    with open(os.path.join(YOLO_LABEL_DIR, label_filename), "w") as f:
        f.write("\n".join(yolo_data))

if __name__ == '__main__':
    # Loop over all XML files
    for xml_file in os.listdir(ANNOTATION_DIR):
        if xml_file.endswith(".xml"):
            xml_path = os.path.join(ANNOTATION_DIR, xml_file)

            # Try to match both .png and .jpg
            base_name = xml_file.replace(".xml", "")
            for ext in [".png", ".jpg"]:
                image_path = os.path.join(IMAGE_DIR, base_name + ext)
                if os.path.exists(image_path):
                    convert_voc_to_yolo(xml_path, image_path)
                    break

    import shutil

    YOLO_IMG_TRAIN = "yolo_data/images/train"
    YOLO_LABEL_TRAIN = "yolo_data/labels/train"
    os.makedirs(YOLO_IMG_TRAIN, exist_ok=True)
    os.makedirs(YOLO_LABEL_TRAIN, exist_ok=True)

    for image_file in os.listdir(IMAGE_DIR):
        if image_file.endswith(".jpg") or image_file.endswith(".png"):
            label_file = image_file.replace(".jpg", ".txt").replace(".png", ".txt")
            src_img = os.path.join(IMAGE_DIR, image_file)
            src_lbl = os.path.join(YOLO_LABEL_DIR, label_file)

            if os.path.exists(src_lbl):
                shutil.copy(src_img, os.path.join(YOLO_IMG_TRAIN, image_file))
                shutil.copy(src_lbl, os.path.join(YOLO_LABEL_TRAIN, label_file))

    print("✅ All matching images and labels copied.")

# Load the trained model
model = YOLO("runs/detect/train6/weights/best.pt")
  # or wherever your best.pt is saved
def detect_and_read_plate(image):
    try:
        results = model.predict(image, conf=0.4)
        print(f"Model prediction results: {results}")
        if not results or not results[0].boxes:
            print("No detection boxes found.")
            return image, "No plate detected"

        boxes = results[0].boxes.xyxy.cpu().numpy()
        print(f"Detection boxes: {boxes}")

        plate_texts = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            plate_img = image[y1:y2, x1:x2]

            # Optional: Preprocess for better OCR
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
            text = pytesseract.image_to_string(gray, config="--psm 8")
            plate_texts.append(text.strip())

            # Draw box and label on original image
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, text.strip(), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        return image, "\n".join(plate_texts) if plate_texts else "No plate detected"
    except Exception as e:
        print(f"Error in detect_and_read_plate: {e}")
        return image, "Error detecting or reading plate"
def app_interface(input_img):
    img = np.array(input_img)
    output_img, result_text = detect_and_read_plate(img)
    return output_img, result_text

gr.Interface(
    fn=app_interface,
    inputs=gr.Image(type="numpy", label="Upload or Capture Car Image"),
    outputs=[gr.Image(label="Detected Image"), gr.Textbox(label="Detected Plate Text")],
    title="ALPR – Automated License Plate Recognition",
    description="Upload or capture an image to detect and read license plates.",
    allow_flagging="never"
).launch()
