import cv2
import numpy as np
import struct
import time
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# 1. MNIST idx 파일 읽기 함수
def load_mnist_images(file_path):
    with open(file_path, 'rb') as f:
        _, num, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.fromfile(f, dtype=np.uint8).reshape(num, rows, cols)
    return images

def load_mnist_labels(file_path):
    with open(file_path, 'rb') as f:
        f.read(8)  # 헤더 부분 스킵
        labels = np.fromfile(f, dtype=np.uint8)
    return labels

# 데이터 로드
print("Loading MNIST Dataset...")
train_images = load_mnist_images("MNIST/train-images.idx3-ubyte")
train_labels = load_mnist_labels("MNIST/train-labels.idx1-ubyte")
test_images = load_mnist_images("MNIST/t10k-images.idx3-ubyte")
test_labels = load_mnist_labels("MNIST/t10k-labels.idx1-ubyte")

# 2. HOG 특징 추출 함수
def extract_hog_features(images):
    win_size = (28, 28)  # 이미지 크기와 맞춤
    block_size = (14, 14)  # 블록 크기 설정
    block_stride = (7, 7)  # 블록 이동 간격
    cell_size = (7, 7)  # 셀 크기 설정
    nbins = 9  # 방향 히스토그램 수
    
    # HOG 초기화
    hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    features = []
    for img in tqdm(images, desc="Extracting HOG Features"):
        img_resized = cv2.resize(img, win_size)
        feature = hog.compute(img_resized)
        features.append(feature.flatten())
    return np.array(features)

# 3. SIFT 특징 추출 함수
def extract_sift_features(images):
    sift = cv2.SIFT_create()
    features = []
    for img in tqdm(images, desc="Extracting SIFT Features"):
        img_resized = cv2.resize(img, (28, 28))
        kp, des = sift.detectAndCompute(img_resized, None)
        if des is not None:
            features.append(des.flatten()[:128])  # SIFT 특징 벡터를 제한
        else:
            features.append(np.zeros(128))  # 특징점이 없을 때
    return np.array(features)

# 4. 모델 학습 및 평가 함수
def train_and_evaluate(train_features, test_features, train_labels, test_labels, model_type="SVM"):
    if model_type == "SVM":
        model = svm.SVC(kernel='linear')
    elif model_type == "kNN":
        model = KNeighborsClassifier(n_neighbors=5)
    
    # 데이터 정규화
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)

    # 모델 학습 시간 측정
    print(f"Training {model_type}...")
    start_time = time.time()
    model.fit(train_features, train_labels)
    train_time = time.time() - start_time

    # 모델 추론 시간 측정
    start_time = time.time()
    predictions = model.predict(test_features)
    inference_time = time.time() - start_time
    
    # 모델 정확도
    acc = accuracy_score(test_labels, predictions)
    print(f"{model_type} Accuracy: {acc:.4f}")
    print(f"{model_type} Training Time: {train_time:.2f} seconds")
    print(f"{model_type} Inference Time: {inference_time:.2f} seconds")
    return acc, train_time, inference_time

# 5. 특징 추출 및 모델 평가
print("\n--- HOG + SVM ---")
hog_train_features = extract_hog_features(train_images)
hog_test_features = extract_hog_features(test_images)
train_and_evaluate(hog_train_features, hog_test_features, train_labels, test_labels, model_type="SVM")

print("\n--- HOG + kNN ---")
train_and_evaluate(hog_train_features, hog_test_features, train_labels, test_labels, model_type="kNN")

print("\n--- SIFT + SVM ---")
sift_train_features = extract_sift_features(train_images)
sift_test_features = extract_sift_features(test_images)
train_and_evaluate(sift_train_features, sift_test_features, train_labels, test_labels, model_type="SVM")

print("\n--- SIFT + kNN ---")
train_and_evaluate(sift_train_features, sift_test_features, train_labels, test_labels, model_type="kNN")
