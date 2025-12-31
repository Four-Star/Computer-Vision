import cv2
import numpy as np
import math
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

def solve1(image_path) :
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

    # 이미지 크기 확인 (shape)
    height, width = img.shape
    # print(height, width)

    # 가우시안 블러 적용 (커널 크기: 5x5, 표준 편차: 0)
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # 회전 각도 리스트
    angles = [0, 30, 60]

    # 가장 직선이 많이 검출된 각도를 찾기 위한 변수
    max_lines = 0
    best_angle = 0
    best_lines = None
    best_rotated_img = None

    # 어파인 변환을 통해 0도, 30도, 60도로 회전
    for angle in angles:
        # 회전 행렬 계산
        M = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)

        # 회전 후 이미지의 새로운 크기를 계산
        abs_cos = abs(M[0, 0]) 
        abs_sin = abs(M[0, 1])
        
        # 새로운 이미지 크기 계산
        bound_w = int(height * abs_sin + width * abs_cos)
        bound_h = int(height * abs_cos + width * abs_sin)
        
        # 회전 중심을 이미지 중앙으로 이동
        M[0, 2] += bound_w / 2 - width / 2
        M[1, 2] += bound_h / 2 - height / 2
        
        # 이미지를 회전하고 새 크기로 변환
        rotated_img = cv2.warpAffine(blurred, M, (bound_w, bound_h))

        # 캐니 엣지 검출
        edges = cv2.Canny(rotated_img, 25, 50)

        # 허프 변환을 사용한 직선 검출 (HoughLines)
        lines = cv2.HoughLines(edges, 1, np.pi/180, 200)

        # 검출된 직선 수를 비교
        num_lines = len(lines) if lines is not None else 0
        # print(f"Angle: {angle}, Number of lines: {num_lines}")
        
        # 가장 많은 직선이 검출된 각도를 기록
        if num_lines > max_lines:
            max_lines = num_lines
            best_angle = angle
            best_lines = lines
            best_rotated_img = rotated_img

    # 중복 직선 제거 함수
    def remove_duplicate_lines(lines, rho_threshold=15, theta_threshold=np.pi/180):
        filtered_lines = []
        
        for line in lines:
            rho, theta = line[0]
            is_duplicate = False
            
            # 기존에 저장된 직선들과 비교하여 중복 여부 확인
            for filtered_line in filtered_lines:
                rho_f, theta_f = filtered_line[0]
                
                # rho 값과 theta 값이 일정 임계값 이하로 차이가 나면 중복으로 간주
                if abs(rho - rho_f) < rho_threshold and abs(theta - theta_f) < theta_threshold:
                    is_duplicate = True
                    break
            
            # 중복이 아니면 추가
            if not is_duplicate:
                filtered_lines.append(line)
        
        return filtered_lines

    # 두 직선의 교점 계산 함수
    def find_intersection(line1, line2):
        rho1, theta1 = line1
        rho2, theta2 = line2

        # 직선의 방정식 (r = x * cos(θ) + y * sin(θ))
        A = np.array([[np.cos(theta1), np.sin(theta1)], 
                    [np.cos(theta2), np.sin(theta2)]])
        B = np.array([[rho1], [rho2]])

        # A * (x, y) = B의 해를 구한다
        if np.linalg.det(A) != 0:  # 역행렬이 존재하는지 확인
            intersection_point = np.linalg.solve(A, B)
            return int(intersection_point[0]), int(intersection_point[1])
        else:
            return None

    # 중복 직선 제거 적용
    if best_lines is not None:
        best_lines = remove_duplicate_lines(best_lines, 40, np.pi/180*2)

    # 가장 직선이 많이 검출된 각도로 변환된 이미지를 사용하여 직선 그리기
    img_color = cv2.cvtColor(best_rotated_img, cv2.COLOR_GRAY2BGR)

    # 가로 및 세로 선들을 저장할 리스트
    horizontal_lines = []
    vertical_lines = []

    # 첫 번째 직선을 기준으로 각도를 비교하여 분류
    if best_lines is not None and len(best_lines) > 0:
        # 첫 번째 직선의 각도 (기준 각도)
        first_rho, first_theta = best_lines[0][0]
        
        for line in best_lines:
            rho, theta = line[0]
            
            # 기준 각도와의 차이 계산
            angle_diff = abs(first_theta - theta)
            
            # 세로선: 기준 직선과 각도 차이가 크면 세로선으로 간주
            if angle_diff > np.pi / 6:  # 30도 이상 차이가 나면 세로선으로 판단
                vertical_lines.append(line)
            else:  # 가로선: 기준 직선과 각도 차이가 작으면 가로선으로 간주
                horizontal_lines.append(line)

    # 가로선에서 가장 바깥쪽 선 제거 (rho 기준으로 가장 작은 값과 가장 큰 값)
    if len(horizontal_lines) > 2:
        horizontal_lines = sorted(horizontal_lines, key=lambda line: line[0][0])  # rho 기준 정렬
        horizontal_lines = horizontal_lines[1:-1]  # 첫 번째와 마지막(가장 작은/큰 rho) 제거

    # 세로선에서 가장 바깥쪽 선 제거 (rho 기준으로 가장 작은 값과 가장 큰 값)
    if len(vertical_lines) > 2:
        vertical_lines = sorted(vertical_lines, key=lambda line: line[0][0])  # rho 기준 정렬
        vertical_lines = vertical_lines[1:-1]  # 첫 번째와 마지막(가장 작은/큰 rho) 제거

    # 가로선 그리기 (파란색으로 표시)
    for line in horizontal_lines:
        rho, theta = line[0]
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        x1 = int(x0 + 3000 * (-b))
        y1 = int(y0 + 3000 * (a))
        x2 = int(x0 - 3000 * (-b))
        y2 = int(y0 - 3000 * (a))
        cv2.line(img_color, (x1, y1), (x2, y2), (255, 0, 0), 2)  # 파란색 선

    # 세로선 그리기 (빨간색으로 표시)
    for line in vertical_lines:
        rho, theta = line[0]
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        x1 = int(x0 + 3000 * (-b))
        y1 = int(y0 + 3000 * (a))
        x2 = int(x0 - 3000 * (-b))
        y2 = int(y0 - 3000 * (a))
        cv2.line(img_color, (x1, y1), (x2, y2), (0, 0, 255), 2)  # 빨간색 선

    # 교점 좌표를 저장할 리스트
    intersections = []

    if vertical_lines and horizontal_lines:
        for v_line in vertical_lines:
            rho1, theta1 = v_line[0]
            for h_line in horizontal_lines:
                rho2, theta2 = h_line[0]
                intersection = find_intersection((rho1, theta1), (rho2, theta2))
                if intersection is not None:
                    intersections.append(intersection)

    inner_intersection = []

    def check_mask(point, img, inner_intersection, threshold=10):
        """주어진 교차점에서 mask_1을 적용하여 대칭성 조건을 확인"""
        x, y = point
        # print(f"point {x} {y}")
        for i in range(19, 3, -1) :
            # 이미지의 경계를 넘어가지 않도록 좌표 제한
            if (y + i >= width or y - i < 0 or
                x + i >= height or x - i < 0):
                return False  # 경계 밖으로 나가면 False 반환
            if ((abs(int(img[x][y + (i)]) - int(img[x][y - (i)])) < threshold and
                abs(int(img[x + (i)][y]) - int(img[x - (i)][y])) < threshold and
                abs(int(img[x][y + (i)]) - int(img[x + (i)][y])) > threshold)) :
                inner_intersection.append((x, y))  # inner 교차점 리스트에 추가
                return True
        return False

    # 교점에 마스크를 적용하여 조건을 만족하는 교점에만 점 그리기
    for point in intersections:
        x, y = point
        if 0 <= x < img_color.shape[1] and 0 <= y < img_color.shape[0]:  # 이미지 범위 내에 있는지 확인
            if check_mask((y, x), best_rotated_img, inner_intersection):  # 마스크 조건 확인
                cv2.circle(img_color, (x, y), 5, (0, 255, 0), -1)

    def distance_point_to_line(x, y, rho, theta):
        """점 (x, y)와 직선 (rho, theta) 사이의 거리를 계산"""
        return abs(x * np.cos(theta) + y * np.sin(theta) - rho)

    def count_points_on_line(line, points, threshold=5):
        """주어진 직선에 속하는 점의 개수를 센다"""
        rho, theta = line
        count = 0
        for point in points:
            y, x = point
            distance = distance_point_to_line(x, y, rho, theta)
            if distance < threshold:  # 임계값 이내의 거리를 가진 점을 직선 위에 있다고 간주
                count += 1
        return count

    # 교점 좌표가 저장된 리스트 intersections가 있다고 가정
    # vertical_lines와 horizontal_lines 리스트가 있다고 가정

    # 직선 상의 초록색 점 개수를 저장할 리스트
    line_point_counts = []

    # 모든 직선에 대해 초록색 점 개수 계산
    for line in vertical_lines + horizontal_lines:
        rho, theta = line[0]
        point_count = count_points_on_line((rho, theta), inner_intersection)
        line_point_counts.append(point_count)

    # 최대 초록색 점 개수 찾기
    max_points_on_line = max(line_point_counts) if line_point_counts else 0

    if max_points_on_line<=7 :
        print("해당 체스판은 8x8입니다.")
    else :
        print("해당 체스판은 10x10입니다.")


    cv2.imshow('img', img)
    cv2.imshow('Edges', edges)
    cv2.imshow('Detected Lines', img_color)
    cv2.waitKey()
    cv2.destroyAllWindows()

# 2. 메인 함수에서 sys.argv를 통해 인자를 처리
if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python hw1_1.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]  # 첫 번째 인자로 이미지 경로 받기
    solve1(image_path)
