import argparse
import torch
from PIL import Image
import cv2
import os

# YOLOv5를 위한 검출 함수
def detect_yolo(model_path, image_path, class_id=1, conf_threshold=0.5):
    # 학습된 모델 불러오기
    model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path, force_reload=True)
    model.conf = conf_threshold  # Confidence threshold 설정

    # 이미지 불러오기
    img = Image.open(image_path).convert('RGB')
    
    # 모델에 이미지 전달
    results = model(img)
    detections = results.pandas().xyxy[0]  # 결과를 DataFrame으로 받음

    # 특정 클래스 ID 확인
    for _, row in detections.iterrows():
        if row['class'] == class_id and row['confidence'] >= conf_threshold:
            return True  # 클래스 검출됨

    return False  # 검출되지 않음

def main():
    # 명령행 인자 설정
    parser = argparse.ArgumentParser(description="Detect Empire State Building in an image.")
    parser.add_argument("image_name", type=str, help="Name of the image file in test_images folder.")  # 이미지 이름만 입력
    args = parser.parse_args()

    # 상대 경로 기반 학습된 모델 경로 설정
    # model_path = os.path.join("yolov5", "runs", "train", "yolo_empire_detect", "weights", "best.pt")
    model_path = os.path.join("model", "best_2.pt")

    class_id = 0  # 엠파이어 스테이트 빌딩 클래스 ID
    conf_threshold = 0.7  # 신뢰도 임계값

    # 테스트 이미지 경로 설정
    image_path = os.path.join("test_images", args.image_name)

    # 이미지 파일 존재 확인
    if not os.path.isfile(image_path):
        print(f"Error: Image file '{image_path}' not found.")
        return

    # 객체 검출 수행
    is_empire_state = detect_yolo(model_path, image_path, class_id, conf_threshold)

    # 결과 출력
    if is_empire_state:
        print(f"{args.image_name}: True - Empire State Building detected.")
    else:
        print(f"{args.image_name}: False - Empire State Building NOT detected.")

    # 결과 이미지 표시 (옵션)
    image = cv2.imread(image_path)
    cv2.imshow("Result", image)
    cv2.waitKey(0)  # 이미지 표시
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()