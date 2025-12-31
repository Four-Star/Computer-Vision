import cv2
import numpy as np
import sys
import os

def adjust_contrast(img, alpha=2.0, beta=50):
    # alpha는 대비 조정 값, beta는 밝기 조정 값
    adjusted = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return adjusted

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


def solve4(image_path) :
    # report 폴더의 이미지 파일 경로 생성
    script_dir = os.path.dirname(__file__)  # 현재 스크립트가 있는 디렉토리 경로
    image_path = os.path.join(script_dir, '..', 'report', image_path)

    # 경로의 유효성 확인
    image_path = os.path.abspath(image_path)  # 절대 경로로 변환
    if not os.path.exists(image_path):
        print(f"이미지 파일이 존재하지 않습니다: {image_path}")
        return
    # 이미지 로드 및 그레이스케일 변환
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # 이미지 크기 가져오기
    height, width = img.shape[:2]

    # 최소 면적 임계값 설정 (이미지 크기의 절반)
    min_contour_area_threshold = (width * height) / 2

    # 명암비 조정 (alpha = 대비, beta = 밝기)
    img = adjust_contrast(img, alpha=1.0, beta=30)  # 대비를 3배로 증가시키고, 밝기는 그대로 유지

    blur = cv2.GaussianBlur(img, (3, 3), 0)
    edged = cv2.Canny(blur, 100, 200)  # Canny 에지 검출

    # 외곽선(컨투어) 찾기
    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cv2.drawContours(img, cnts, -1, (0, 255, 0))  # 모든 컨투어를 그리기

    # 컨투어 중에서 영역이 큰 것부터 정렬
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    # print(cnts)

    for c in cnts:
        peri = cv2.arcLength(c, True)  # 둘레 길이 계산
        vertices = cv2.approxPolyDP(c, 0.02 * peri, True)  # 근사 다각형 계산
        if len(vertices) == 4:  # 꼭짓점이 4개인 다각형만 선택
            break

    if vertices is not None and cv2.contourArea(vertices) > min_contour_area_threshold:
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

    else:
        # 경계선이 작으면 원본 이미지를 사용
        print("선택된 경계선이 너무 작아서 원본 이미지를 사용합니다.")
        warped = img.copy()

    # 샤프닝 적용
    warped = apply_unsharp_mask(warped, blur_ksize=(5, 5), sigma=1.5, amount=1.5, threshold=10)

    # 가우시안 블러로 노이즈 제거
    blurred = cv2.GaussianBlur(warped, (9, 9), 2)

    # 허프 변환을 이용한 원 검출
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                               param1=60, param2=30, minRadius=10, maxRadius=30)

    light_pieces = 0
    dark_pieces = 0

    # 검출된 원이 있는 경우 처리
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")

        for (x, y, r) in circles:
            # 원을 이미지에 그림
            cv2.circle(warped, (x, y), r, (0, 255, 0), 2)

            # 원 내부의 밝기 평균을 계산하여 밝은지 어두운지 판단
            mask = np.zeros_like(warped)
            cv2.circle(mask, (x, y), r, 255, -1)
            mean_val = cv2.mean(warped, mask=mask)[0]

            if mean_val > 127:  # 밝기 임계값을 기준으로 말 구분 (127은 중간값)
                light_pieces += 1
            else:
                dark_pieces += 1

    # 결과 출력
    print(f"W : {light_pieces}, B : {dark_pieces}")

    # 결과 출력
    cv2.imshow('Original', img)
    cv2.imshow('Warped', warped)
    cv2.imshow('Detected Pieces', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python hw1_3.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]  # 첫 번째 인자로 이미지 경로 받기
    solve4(image_path)