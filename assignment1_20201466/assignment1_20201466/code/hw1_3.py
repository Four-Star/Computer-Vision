import cv2
import numpy as np
import sys
import os

def apply_unsharp_mask(img, blur_ksize=(9, 9), sigma=2.0, amount=1.5, threshold=0):
    # 원본 이미지를 가우시안 블러 처리
    blurred = cv2.GaussianBlur(img, blur_ksize, sigma)

    # 원본 이미지와 블러 처리된 이미지의 차이를 구하여 샤프닝 효과 생성
    sharpened = cv2.addWeighted(img, 1 + amount, blurred, -amount, 0)

    # 임계값을 적용하여 작은 변화 무시 (optional)
    if threshold > 0:
        low_contrast_mask = np.abs(img - blurred) < threshold
        np.copyto(sharpened, img, where=low_contrast_mask)

    return sharpened

def solve3(image_path) :
    # report 폴더의 이미지 파일 경로 생성
    script_dir = os.path.dirname(__file__)  # 현재 스크립트가 있는 디렉토리 경로
    image_path = os.path.join(script_dir, '..', 'report', image_path)

    # 경로의 유효성 확인
    image_path = os.path.abspath(image_path)  # 절대 경로로 변환
    if not os.path.exists(image_path):
        print(f"이미지 파일이 존재하지 않습니다: {image_path}")
        return
    
    # 이미지 읽기
    image = cv2.imread(image_path)
    img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 샤프닝 적용
    img = apply_unsharp_mask(img, blur_ksize=(5, 5), sigma=5, amount=1.5, threshold=10)

    blur = cv2.GaussianBlur(img, (3, 3), 0)
    edged = cv2.Canny(blur, 50, 150)  # Canny 에지 검출

    # 외곽선(컨투어) 찾기
    cnts, hierarchy = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    cv2.drawContours(image, cnts, -1, (0, 255, 0), thickness=3)  # 모든 컨투어를 그리기

    # 컨투어 중에서 영역이 큰 것부터 정렬
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

    # 컨투어들의 크기 차이를 확인하여 급격히 커지는 경계선 선택
    prev_area = 1
    boundary_contour = None
    
    # 컨투어를 역순으로 순회하며 경계선 찾기
    for i, c in enumerate(reversed(cnts)):
        peri = cv2.arcLength(c, True)  # 둘레 길이 계산
        vertices = cv2.approxPolyDP(c, 0.02 * peri, True)  # 근사 다각형 계산

        # 4각형인 경우에만 진행
        if len(vertices) == 4:
            area = cv2.contourArea(c)
            # print(area)

            # 크기 비교: 면적이 0이 아니고, 이전 면적과 1.3배 차이가 나는 경우
            if area != 0 and prev_area != 0 and area / prev_area > 1.3:
                # 역순이므로 인덱스를 cnts 내에서 올바르게 참조하려면 i를 cnts 인덱스로 조정
                boundary_contour = cnts[len(cnts) - i - 1]  # 직전 컨투어 선택
                cv2.drawContours(image, [boundary_contour], -1, (0, 0, 255), thickness=3)
            prev_area = area

    # boundary_contour가 선택되지 않은 경우
    if boundary_contour is None:
        boundary_contour = cnts[0]  # 가장 큰 컨투어를 기본 선택

    # 선택된 경계선에 대해 작업 진행
    peri = cv2.arcLength(boundary_contour, True)  # 둘레 길이 계산
    vertices = cv2.approxPolyDP(boundary_contour, 0.02 * peri, True)  # 근사 다각형 계산

    # 선택된 다각형의 꼭짓점을 4x2 배열로 변환
    pts = vertices.reshape(4, 2)
    for x, y in pts:
        cv2.circle(img, (x, y), 10, (0, 255, 0), -1)  # 꼭짓점에 원을 그려 표시

    # print(pts)

    # 원근 변환을 위한 좌표 설정
    # 좌표가 좌상, 우상, 우하, 좌하 순서로 정렬되어야 함
    pts = sorted(pts, key=lambda p: (p[1], p[0]))  # y 좌표로 정렬한 후, x 좌표로 정렬

    # 4개의 좌표를 각각 (좌상, 우상, 우하, 좌하) 순서로 정렬하는 함수
    pts = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")

    # x + y 값이 가장 작은 것이 좌상, 가장 큰 것이 우하
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # 좌상 (Top-left)
    rect[2] = pts[np.argmax(s)]  # 우하 (Bottom-right)

    # x - y 값이 가장 작은 것이 우상, 가장 큰 것이 좌하
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # 우상 (Top-right)
    rect[3] = pts[np.argmax(diff)]  # 좌하 (Bottom-left)

    # 변환 후 좌표 (원하는 변환 결과의 크기)
    width, height = 500, 500  # 변환된 이미지의 너비와 높이
    pts2 = np.float32([[0, 0], [width, 0], [width, height], [0, height]])

    # 원근 변환 행렬 계산
    pts1 = np.float32(rect)
    M = cv2.getPerspectiveTransform(pts1, pts2)

    # 원근 변환 적용
    warped = cv2.warpPerspective(img, M, (width, height))

    # 결과 출력
    cv2.imshow('Color', image)
    cv2.imshow('Original', img)
    cv2.imshow('Warped', warped)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python hw1_3.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]  # 첫 번째 인자로 이미지 경로 받기
    solve3(image_path)