import locale
locale.setlocale(locale.LC_ALL, 'C')

import cv2
import imageio
import mediapipe as mp
import numpy as np
import os
import glob
from database import add_frame_and_feature

mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose

# Initialize MediaPipe models
hands_detector = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
face_detector = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)

def normalize_landmarks(landmarks, reference_idx=0):
    """
    Normalizes landmarks to make them translation and scale invariant.
    Subtracts reference point (e.g., wrist) from all points, then scales by max distance.
    """
    if not landmarks:
        return []
    
    # Extract x, y
    points = np.array([[lm.x, lm.y] for lm in landmarks.landmark])
    
    # Translation invariance
    reference_point = points[reference_idx]
    points = points - reference_point
    
    # Scale invariance
    max_dist = np.max(np.linalg.norm(points, axis=1))
    if max_dist > 0:
        points = points / max_dist
        
    return points.flatten().tolist()

def extract_features(image_rgb, target_feature):
    if target_feature == 'El':
        results = hands_detector.process(image_rgb)
        if results.multi_hand_landmarks:
            return normalize_landmarks(results.multi_hand_landmarks[0], reference_idx=0)
            
    elif target_feature == 'Yüz':
        results = face_detector.process(image_rgb)
        if results.multi_face_landmarks:
            return normalize_landmarks(results.multi_face_landmarks[0], reference_idx=1)
            
    return None

def process_video(video_path, project_id, target_feature, output_dir, progress_callback=None):
    try:
        reader = imageio.get_reader(video_path)
    except Exception as e:
        raise ValueError(f"Video açılamadı veya desteklenmeyen format. Hata detayları: {str(e)}")
        
    # Get total frames quickly using OpenCV
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    if total_frames <= 0:
        total_frames = 1000 # Fallback

        
    count = 0
    extracted_count = 0
    
    os.makedirs(output_dir, exist_ok=True)
    
    for frame_rgb in reader:
        features = extract_features(frame_rgb, target_feature)
        
        if features is not None:
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            frame_filename = f"proj_{project_id}_frame_{count}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame_bgr)
            add_frame_and_feature(project_id, frame_path, count, features)
            extracted_count += 1
                
        count += 1
        if progress_callback and total_frames > 0 and count % 5 == 0:
            percent = int((count / total_frames) * 100)
            progress_callback(min(percent, 99)) # 99 so it hits 100 at the end

    reader.close()
    print(f"Video işleme tamamlandı. Elde edilen özellikli kare sayısı: {extracted_count}")
    if extracted_count == 0:
        raise ValueError("Videodan hiçbir kare/özellik çıkarılamadı. Videoda hedeflenen özellik bulunmamış olabilir.")

def process_image_folder(folder_path, project_id, target_feature, output_dir, progress_callback=None):
    image_paths = []
    for ext in ('*.png', '*.jpg', '*.jpeg'):
        image_paths.extend(glob.glob(os.path.join(folder_path, ext)))
        image_paths.extend(glob.glob(os.path.join(folder_path, ext.upper())))
        
    os.makedirs(output_dir, exist_ok=True)
    
    extracted_count = 0
    for idx, path in enumerate(image_paths):
        frame = cv2.imread(path)
        if frame is None:
            continue
            
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        features = extract_features(image_rgb, target_feature)
        
        if features is not None:
            frame_filename = f"proj_{project_id}_img_{idx}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame)
            add_frame_and_feature(project_id, frame_path, idx, features)
            extracted_count += 1
            
        if progress_callback:
            percent = int(((idx + 1) / total_images) * 100)
            progress_callback(percent)
            
    print("Klasör işleme tamamlandı.")
    if extracted_count == 0:
        raise ValueError("Klasörden hiçbir resim/özellik çıkarılamadı. Resimler bozuk olabilir veya belirtilen özellik (El/Yüz) bulunamadı.")

def get_live_features(frame_rgb, target_feature):
    features = None
    landmarks = None
    
    if target_feature == 'El':
        results = hands_detector.process(frame_rgb)
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            features = normalize_landmarks(landmarks, reference_idx=0)
            
    elif target_feature == 'Yüz':
        results = face_detector.process(frame_rgb)
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            features = normalize_landmarks(landmarks, reference_idx=1)
            
    return features, landmarks
