import locale
locale.setlocale(locale.LC_ALL, 'C')

import sys
import os
import cv2
import threading
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QLineEdit, QComboBox, QFileDialog, 
                             QStackedWidget, QListWidget, QListWidgetItem, QMessageBox)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, pyqtSlot, QThread
from PyQt6.QtGui import QImage, QPixmap, QFont
import mediapipe as mp

import database
from processor import process_video, process_image_folder, get_live_features
from matcher import find_closest_match

# Stylesheet for dark modern UI
STYLESHEET = """
QMainWindow {
    background-color: #1e1e2e;
    color: #cdd6f4;
}
QWidget {
    background-color: #1e1e2e;
    color: #cdd6f4;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
QLabel {
    font-size: 14px;
}
QLabel#title {
    font-size: 24px;
    font-weight: bold;
    color: #89b4fa;
    margin-bottom: 20px;
}
QPushButton {
    background-color: #89b4fa;
    color: #11111b;
    border: none;
    border-radius: 6px;
    padding: 10px 20px;
    font-weight: bold;
    font-size: 14px;
}
QPushButton:hover {
    background-color: #74c7ec;
}
QPushButton:disabled {
    background-color: #45475a;
    color: #a6adc8;
}
QLineEdit, QComboBox, QSpinBox {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 4px;
    padding: 8px;
    font-size: 14px;
}
QListWidget {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 4px;
    padding: 5px;
}
QListWidget::item {
    padding: 10px;
    border-bottom: 1px solid #45475a;
}
QListWidget::item:selected {
    background-color: #45475a;
}
"""

class ProcessThread(QThread):
    finished = pyqtSignal()
    error = pyqtSignal(str)
    progress = pyqtSignal(int)
    
    def __init__(self, project_id, p_type, feature, path, output_dir):
        super().__init__()
        self.project_id = project_id
        self.p_type = p_type
        self.feature = feature
        self.path = path
        self.output_dir = output_dir
        
    def run(self):
        try:
            def cb(p):
                self.progress.emit(p)
                
            if self.p_type == "Video":
                process_video(self.path, self.project_id, self.feature, self.output_dir, progress_callback=cb)
            else:
                process_image_folder(self.path, self.project_id, self.feature, self.output_dir, progress_callback=cb)
            self.progress.emit(100)
            self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("El/Yüz Takibi ve Eşleştirme")
        self.resize(1000, 700)
        self.setStyleSheet(STYLESHEET)
        
        # Init DB
        database.init_db()
        
        # Setup output directory
        self.output_dir = os.path.join(os.getcwd(), 'processed_data')
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.stacked_widget = QStackedWidget()
        self.setCentralWidget(self.stacked_widget)
        
        # Create screens
        self.home_screen = self.create_home_screen()
        self.new_project_screen = self.create_new_project_screen()
        self.live_screen = self.create_live_screen()
        
        self.stacked_widget.addWidget(self.home_screen)
        self.stacked_widget.addWidget(self.new_project_screen)
        self.stacked_widget.addWidget(self.live_screen)
        
        self.load_projects()
        
        # State variables
        self.current_project_id = None
        self.current_project_records = []
        self.current_target_feature = None
        
        # Camera
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    # --- Home Screen ---
    def create_home_screen(self):
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        title = QLabel("Projelerim")
        title.setObjectName("title")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        self.project_list = QListWidget()
        self.project_list.setMinimumWidth(400)
        layout.addWidget(self.project_list)
        
        btn_layout = QHBoxLayout()
        self.btn_open = QPushButton("Projeyi Aç")
        self.btn_open.clicked.connect(self.open_project)
        self.btn_delete = QPushButton("Projeyi Sil")
        self.btn_delete.setStyleSheet("background-color: #f38ba8; color: #11111b;")
        self.btn_delete.clicked.connect(self.delete_project)
        self.btn_new = QPushButton("Yeni Proje")
        self.btn_new.clicked.connect(lambda: self.stacked_widget.setCurrentWidget(self.new_project_screen))
        
        btn_layout.addWidget(self.btn_open)
        btn_layout.addWidget(self.btn_delete)
        btn_layout.addWidget(self.btn_new)
        layout.addLayout(btn_layout)
        
        widget.setLayout(layout)
        return widget

    def load_projects(self):
        self.project_list.clear()
        projects = database.get_projects()
        for p in projects:
            # p: id, name, type, target_feature, created_at
            item = QListWidgetItem(f"[{p[2]} - {p[3]}] {p[1]} (ID: {p[0]})")
            item.setData(Qt.ItemDataRole.UserRole, p)
            self.project_list.addItem(item)

    def delete_project(self):
        selected = self.project_list.selectedItems()
        if not selected:
            QMessageBox.warning(self, "Hata", "Lütfen silmek için bir proje seçin.")
            return
            
        reply = QMessageBox.question(self, "Silmeyi Onayla", "Seçili projeyi silmek istediğinize emin misiniz?",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            project_data = selected[0].data(Qt.ItemDataRole.UserRole)
            database.delete_project(project_data[0])
            self.load_projects()

    def open_project(self):
        selected = self.project_list.selectedItems()
        if not selected:
            QMessageBox.warning(self, "Hata", "Lütfen bir proje seçin.")
            return
            
        project_data = selected[0].data(Qt.ItemDataRole.UserRole)
        self.current_project_id = project_data[0]
        self.current_target_feature = project_data[3]
        
        # Load features to memory
        self.current_project_records = database.get_project_features(self.current_project_id)
        
        self.live_title.setText(f"Canlı Eşleştirme - {project_data[1]}")
        self.stacked_widget.setCurrentWidget(self.live_screen)

    # --- New Project Screen ---
    def create_new_project_screen(self):
        widget = QWidget()
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        title = QLabel("Yeni Proje Oluştur")
        title.setObjectName("title")
        layout.addWidget(title)
        
        # Form
        self.inp_name = QLineEdit()
        self.inp_name.setPlaceholderText("Proje Adı")
        layout.addWidget(self.inp_name)
        
        self.combo_type = QComboBox()
        self.combo_type.addItems(["Video", "Klasör"])
        layout.addWidget(self.combo_type)
        
        self.combo_feature = QComboBox()
        self.combo_feature.addItems(["El", "Yüz"])
        layout.addWidget(self.combo_feature)
        
        # File selector
        file_layout = QHBoxLayout()
        self.inp_path = QLineEdit()
        self.inp_path.setReadOnly(True)
        self.btn_browse = QPushButton("Gözat")
        self.btn_browse.clicked.connect(self.browse_file)
        file_layout.addWidget(self.inp_path)
        file_layout.addWidget(self.btn_browse)
        layout.addLayout(file_layout)
        
        self.lbl_status = QLabel("")
        layout.addWidget(self.lbl_status)
        
        btn_layout = QHBoxLayout()
        self.btn_process = QPushButton("İşle ve Kaydet")
        self.btn_process.clicked.connect(self.process_new_project)
        self.btn_cancel = QPushButton("İptal")
        self.btn_cancel.clicked.connect(lambda: self.stacked_widget.setCurrentWidget(self.home_screen))
        
        btn_layout.addWidget(self.btn_process)
        btn_layout.addWidget(self.btn_cancel)
        layout.addLayout(btn_layout)
        
        widget.setLayout(layout)
        return widget
        
    def browse_file(self):
        p_type = self.combo_type.currentText()
        if p_type == "Video":
            path, _ = QFileDialog.getOpenFileName(self, "Video Seç", "", "Video Files (*.mp4 *.avi *.mkv)")
        else:
            path = QFileDialog.getExistingDirectory(self, "Klasör Seç")
            
        if path:
            self.inp_path.setText(path)
            
    def process_new_project(self):
        name = self.inp_name.text().strip()
        p_type = self.combo_type.currentText()
        feature = self.combo_feature.currentText()
        path = self.inp_path.text().strip()
        
        if not name or not path:
            QMessageBox.warning(self, "Hata", "Lütfen tüm alanları doldurun.")
            return
            
        # Create DB record
        project_id = database.create_project(name, p_type, feature)
        
        self.btn_process.setEnabled(False)
        self.lbl_status.setText("İşleniyor, lütfen bekleyin...")
        
        # Process in thread to not freeze UI
        self.worker = ProcessThread(project_id, p_type, feature, path, self.output_dir)
        self.worker.progress.connect(self._processing_progress)
        self.worker.finished.connect(self._processing_done)
        self.worker.error.connect(self._processing_error)
        self.worker.start()
        
    def _processing_progress(self, p):
        self.lbl_status.setText(f"İşleniyor... %{p} tamamlandı")
        
    def _processing_error(self, err_msg):
        self.lbl_status.setText("Hata oluştu.")
        self.btn_process.setEnabled(True)
        # Hatalı/boş projeyi veritabanından sil
        database.delete_project(self.worker.project_id)
        QMessageBox.critical(self, "İşlem Hatası", str(err_msg))
        print("Error processing:", err_msg)
            
    def _processing_done(self):
        self.load_projects()
        self.btn_process.setEnabled(True)
        self.lbl_status.setText("İşlem tamamlandı!")
        self.stacked_widget.setCurrentWidget(self.home_screen)

    # --- Live Screen ---
    def create_live_screen(self):
        widget = QWidget()
        layout = QVBoxLayout()
        
        top_layout = QHBoxLayout()
        self.btn_back = QPushButton("Geri")
        self.btn_back.clicked.connect(self.close_camera_and_go_back)
        self.live_title = QLabel("Canlı Eşleştirme")
        self.live_title.setObjectName("title")
        top_layout.addWidget(self.btn_back)
        top_layout.addWidget(self.live_title)
        top_layout.addStretch()
        layout.addLayout(top_layout)
        
        self.btn_start_cam = QPushButton("Kamerayı Aç")
        self.btn_start_cam.clicked.connect(self.toggle_camera)
        layout.addWidget(self.btn_start_cam)
        
        video_layout = QHBoxLayout()
        
        # Camera Feed
        cam_layout = QVBoxLayout()
        cam_layout.addWidget(QLabel("Kamera"))
        self.lbl_cam = QLabel()
        self.lbl_cam.setFixedSize(480, 360)
        self.lbl_cam.setStyleSheet("background-color: black;")
        cam_layout.addWidget(self.lbl_cam)
        video_layout.addLayout(cam_layout)
        
        # Matched Feed
        match_layout = QVBoxLayout()
        match_layout.addWidget(QLabel("Eşleşen Kare"))
        self.lbl_match = QLabel()
        self.lbl_match.setFixedSize(480, 360)
        self.lbl_match.setStyleSheet("background-color: black;")
        match_layout.addWidget(self.lbl_match)
        video_layout.addLayout(match_layout)
        
        layout.addLayout(video_layout)
        widget.setLayout(layout)
        return widget
        
    def close_camera_and_go_back(self):
        if self.timer.isActive():
            self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_start_cam.setText("Kamerayı Aç")
        self.lbl_cam.clear()
        self.lbl_match.clear()
        self.stacked_widget.setCurrentWidget(self.home_screen)

    def toggle_camera(self):
        if self.timer.isActive():
            self.timer.stop()
            if self.cap:
                self.cap.release()
            self.btn_start_cam.setText("Kamerayı Aç")
        else:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                QMessageBox.warning(self, "Hata", "Kamera açılamadı!")
                return
            self.timer.start(30) # ~30fps
            self.btn_start_cam.setText("Kamerayı Kapat")

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return
            
        frame = cv2.flip(frame, 1) # Mirror
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Get features and landmarks
        features, landmarks = get_live_features(frame_rgb, self.current_target_feature)
        
        # Draw landmarks on frame
        if landmarks:
            if self.current_target_feature == 'El':
                mp.solutions.drawing_utils.draw_landmarks(frame, landmarks, mp.solutions.hands.HAND_CONNECTIONS)
            elif self.current_target_feature == 'Yüz':
                mp.solutions.drawing_utils.draw_landmarks(frame, landmarks, mp.solutions.face_mesh.FACEMESH_TESSELATION)
                
            # Find match
            best_match = find_closest_match(features, self.current_project_records)
            if best_match:
                match_path = best_match['file_path']
                if os.path.exists(match_path):
                    # Show match
                    match_img = cv2.imread(match_path)
                    if match_img is not None:
                        match_img = cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB)
                        h, w, ch = match_img.shape
                        bytes_per_line = ch * w
                        qt_match = QImage(match_img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
                        pix_match = QPixmap.fromImage(qt_match).scaled(self.lbl_match.size(), Qt.AspectRatioMode.KeepAspectRatio)
                        self.lbl_match.setPixmap(pix_match)
        
        # Show camera feed
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        # Convert BGR to RGB for Qt
        frame_rgb_qt = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qt_img = QImage(frame_rgb_qt.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qt_img).scaled(self.lbl_cam.size(), Qt.AspectRatioMode.KeepAspectRatio)
        self.lbl_cam.setPixmap(pix)

    def closeEvent(self, event):
        if self.timer.isActive():
            self.timer.stop()
        if self.cap is not None:
            self.cap.release()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
