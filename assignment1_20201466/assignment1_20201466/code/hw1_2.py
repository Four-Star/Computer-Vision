import cv2
import numpy as np
import sys
import os

# 전역 변수로 좌표 저장
points = []

# 마우스 클릭 이벤트 처리 함수
def mouse_callback(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            

def solve2(image_path) :
# 이미지 로드
    # report 폴더의 이미지 파일 경로 생성
    script_dir = os.path.dirname(__file__)  # 현재 스크립트가 있는 디렉토리 경로
    image_path = os.path.join(script_dir, '..', 'report', image_path)

    # 경로의 유효성 확인
    image_path = os.path.abspath(image_path)  # 절대 경로로 변환
    if not os.path.exists(image_path):
        print(f"이미지 파일이 존재하지 않습니다: {image_path}")
        return
    # 이미지 읽기
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Error: Could not load image at '{image_path}'")
        sys.exit(1)

    # 윈도우 생성 및 마우스 콜백 설정
    cv2.namedWindow('Image')
    cv2.setMouseCallback('Image', mouse_callback)

    # 사용자로부터 좌표 4개 입력 받기
    while len(points) < 4:
        cv2.imshow('Image', img)
        cv2.waitKey(1)

    # 좌상단부터 시계방향으로 선택된 좌표
    pts1 = np.float32(points)

    # 변환 후의 좌표 (정사각형 이미지로 변환할 크기)
    output_size = 500
    pts2 = np.float32([[0, 0], [output_size, 0], [output_size, output_size], [0, output_size]])

    # 원근 변환 행렬 계산
    M = cv2.getPerspectiveTransform(pts1, pts2)

    # 원근 변환 적용
    dst = cv2.warpPerspective(img, M, (output_size, output_size))

    # 결과 출력
    cv2.imshow('Warped Image', dst)
    cv2.imwrite('transformed_output.png', dst)  # 변환된 이미지 저장
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# 2. 메인 함수에서 sys.argv를 통해 인자를 처리
if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python hw1_1.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]  # 첫 번째 인자로 이미지 경로 받기
    solve2(image_path)