import os
import numpy as np
import cv2
import face_recognition
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

FEATURES = {
    "chin": list(range(0, 17)),
    "left_eyebrow": list(range(17, 22)),
    "right_eyebrow": list(range(22, 27)),
    "nose_bridge": list(range(27, 31)),
    "nose_tip": list(range(31, 36)),
    "left_eye": list(range(36, 42)),
    "right_eye": list(range(42, 48)),
    "top_lip": list(range(48, 55)),
    "bottom_lip": list(range(55, 60)),
}

def euclidean_distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def compare_features(landmarks1, landmarks2):
    feature_scores = {}
    for feature in FEATURES.keys():
        pts1 = landmarks1.get(feature, [])
        pts2 = landmarks2.get(feature, [])
        if not pts1 or not pts2 or len(pts1) != len(pts2):
            feature_scores[feature] = 0
            continue
        dists = [euclidean_distance(p1, p2) for p1, p2 in zip(pts1, pts2)]
        avg_dist = sum(dists) / len(dists)
        feature_scores[feature] = avg_dist
    return feature_scores

def normalize_scores(feature_scores):
    max_dist = max(feature_scores.values()) if feature_scores else 1
    normalized = {}
    for f, dist in feature_scores.items():
        if dist == 0:
            sim = 100.0
        elif max_dist > 0:
            sim = max(0, 1 - dist / max_dist) * 100
        else:
            sim = 0
        normalized[f] = sim
    return normalized

def draw_heatmap(image, landmarks1, landmarks2):
    overlay = image.copy()
    alpha = 0.6
    for feature in FEATURES.keys():
        pts1 = landmarks1.get(feature, [])
        pts2 = landmarks2.get(feature, [])
        if not pts1 or not pts2 or len(pts1) != len(pts2):
            continue
        dists = [euclidean_distance(p1, p2) for p1, p2 in zip(pts1, pts2)]
        avg_dist = sum(dists) / len(dists)
        color_intensity = int(min(255, avg_dist * 10))
        color = (0, 255 - color_intensity, color_intensity)  # BGR: green to red gradient
        pts = np.array(pts1, np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=3)
        cv2.fillPoly(overlay, [pts], color=color)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    return image

@app.route('/api/compare', methods=['POST'])
def compare():
    f1 = request.files.get('file1')
    f2 = request.files.get('file2')
    if not f1 or not f2:
        return jsonify({"error": "Both images are required"}), 400

    path1 = os.path.join(UPLOAD_FOLDER, "img1.jpg")
    path2 = os.path.join(UPLOAD_FOLDER, "img2.jpg")
    f1.save(path1)
    f2.save(path2)

    img1 = face_recognition.load_image_file(path1)
    img2 = face_recognition.load_image_file(path2)

    landmarks1_list = face_recognition.face_landmarks(img1)
    landmarks2_list = face_recognition.face_landmarks(img2)

    if not landmarks1_list or not landmarks2_list:
        return jsonify({"error": "Face not detected in one or both images"}), 400

    landmarks1 = landmarks1_list[0]
    landmarks2 = landmarks2_list[0]

    raw_scores = compare_features(landmarks1, landmarks2)
    feature_scores = normalize_scores(raw_scores)
    overall_similarity = sum(feature_scores.values()) / len(feature_scores) if feature_scores else 0

    img1_cv = cv2.cvtColor(img1, cv2.COLOR_RGB2BGR)
    heatmap_img = draw_heatmap(img1_cv, landmarks1, landmarks2)

    os.makedirs("static", exist_ok=True)
    heatmap_path = os.path.join("static", "heatmap.jpg")
    cv2.imwrite(heatmap_path, heatmap_img)

    return jsonify({
        "feature_scores": feature_scores,
        "overall_similarity": overall_similarity,
        "heatmap_url": "/static/heatmap.jpg"
    })

if __name__ == '__main__':
    app.run(debug=True)
