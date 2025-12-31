import os
import sys
import torch
import cv2

# YOLOv5 모델 경로 설정
# MODEL_2_PATH = os.path.join("yolov5", "runs", "train", "yolo_empire_detect", "weights", "best.pt")  # 유무 판단 모델
# MODEL_3_PATH = os.path.join("yolov5", "runs", "train", "empire_yolo_training", "weights", "best.pt")
MODEL_2_PATH = os.path.join("model", "best_2.pt")  # 유무 판단 모델
MODEL_3_PATH = os.path.join("model", "best_3.pt")  # 객체 검출 모델

# 클래스 ID 및 신뢰도 기준
CLASS_ID = 0  # 엠파이어 스테이트 빌딩 클래스 ID
CONF_THRESHOLD_2 = 0.7  # 신뢰도 임계값
CONF_THRESHOLD_3 = 0.3  # 신뢰도 임계값

# 모델 불러오기
print("Loading models...")
model_2 = torch.hub.load('ultralytics/yolov5', 'custom', path=MODEL_2_PATH, force_reload=True)  # 유무 판단 모델
model_3 = torch.hub.load('ultralytics/yolov5', 'custom', path=MODEL_3_PATH, force_reload=True)  # 객체 검출 모델
print("Models loaded successfully!")

def detect_and_display(image_path):
    # 이미지 읽기
    img = cv2.imread(image_path)
    if img is None:
        print(f"이미지를 불러올 수 없습니다: {image_path}")
        return

    # 1. **2번 모델**로 존재 여부 판단
    print("Step 1: Checking presence of Empire State Building...")
    results_2 = model_2(image_path)
    pred_2 = results_2.pandas().xyxy[0]
    
    detected = any((int(row['class']) == CLASS_ID and row['confidence'] > CONF_THRESHOLD_2) for _, row in pred_2.iterrows())

    if not detected:
        print("False: Empire State Building not detected.")
        cv2.imshow("Detection", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
    print("True: Empire State Building detected. Proceeding to object detection...")

    # 2. **3번 모델**로 객체 검출 및 Bounding Box 표시
    print("Step 2: Detecting and displaying bounding boxes...")
    results_3 = model_3(image_path)
    pred_3 = results_3.pandas().xyxy[0]

    # Bounding Box 그리기
    for _, row in pred_3.iterrows():
        if int(row['class']) == CLASS_ID and row['confidence'] > CONF_THRESHOLD_3:
            x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)  # 빨간색 바운딩 박스
            print(f"Bounding Box: {x1}, {y1}, {x2}, {y2} (신뢰도: {row['confidence']:.2f})")

    # 결과 이미지 표시
    cv2.imshow("Empire State Building Detection", img)
    print("아무 키나 누르면 종료됩니다...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("사용법: python hybrid_detect.py [image_name]")
        sys.exit(1)

    # 이미지 경로 설정
    image_name = sys.argv[1]
    image_path = os.path.join("test_images", image_name)

    # 검출 및 바운딩 박스 표시
    detect_and_display(image_path)
