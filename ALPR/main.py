import os
import xml.etree.ElementTree as ET
import cv2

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

    from ultralytics import YOLO
    model = YOLO("yolov5s.pt")
    model.train(data="data.yaml", epochs=5, imgsz=640)
    
    results = model.val()  # runs validation on the validation dataset specified in data.yaml
    print(f"Model evaluation results: {results}")
    if hasattr(results, 'metrics'):
        print(f"Accuracy metrics: {results.metrics}")
    else:
        print("Accuracy metrics not found in results.")
    


