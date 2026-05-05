import sys
import time
import cv2
import numpy as np
import socket
import torch
import threading
from pathlib import Path
from queue import Queue, Empty
from datetime import datetime
from collections import deque
from PIL import Image

# PyQt5 依赖
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *

# --- 导入 YOLOv8 相关依赖 ---
try:
    from ultralytics import YOLO
    import supervision as sv
except ImportError as e:
    print(f"Import Error: {e}")
    print("Please install: pip install ultralytics supervision")

# --- 导入团队分类相关依赖 ---
try:
    from transformers import AutoProcessor, SiglipVisionModel
    import umap
    from sklearn.cluster import KMeans
except ImportError as e:
    print(f"Import Error: {e}")
    print("Please install: pip install transformers umap-learn scikit-learn sentencepiece")

# ================= 配色方案 =================
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = SCRIPT_DIR / "models" / "football-player-detection.pt"

STYLE_CONFIG = {
    'primary': '#1a5490',      # 深蓝
    'secondary': '#f39c12',    # 橙色
    'success': '#27ae60',      # 绿色
    'warning': '#e74c3c',      # 红色
    'bg_dark': '#2c3e50',      # 深灰
    'bg_light': '#ecf0f1',     # 浅灰背景
    'accent': '#3498db'        # 亮蓝
}

# 定义类别颜色 (BGR格式)
CLASS_COLORS = {
    'goalkeeper': (0, 165, 255),  # 橙色
    'player': (255, 0, 0),        # 蓝色（默认）
    'referee': (0, 255, 0),       # 绿色
    'ball': (0, 255, 255)         # 黄色
}

# 团队颜色（用于player和goalkeeper）
TEAM_COLORS = {
    0: (255, 0, 0),    # 蓝色 - 队伍0
    1: (0, 0, 255)     # 红色 - 队伍1
}

# ================= 核心逻辑类 =================

class BallTracker:
    """追踪足球位置历史，用于绘制轨迹"""
    def __init__(self, buffer_size: int = 10):
        self.buffer = deque(maxlen=buffer_size)

    def update(self, ball_position: np.ndarray) -> None:
        """更新球的位置"""
        self.buffer.append(ball_position)

    def get_trajectory(self) -> np.ndarray:
        """获取轨迹点"""
        if len(self.buffer) < 2:
            return np.array([])
        return np.array(self.buffer)

class TeamClassifier:
    """使用SigLIP+UMAP+KMeans进行团队分类"""
    def __init__(self, device='cpu', batch_size=8):
        self.device = device
        self.batch_size = batch_size
        self.features_model = None
        self.processor = None
        self.reducer = None
        self.cluster_model = None
        self.fitted = False

        try:
            print("[INFO] Loading SigLIP model...")
            self.features_model = SiglipVisionModel.from_pretrained(
                'google/siglip-base-patch16-224'
            )
            print("[INFO] SigLIP model loaded, moving to device...")
            self.features_model = self.features_model.to(device)

            print("[INFO] Loading SigLIP processor...")
            self.processor = AutoProcessor.from_pretrained(
                'google/siglip-base-patch16-224'
            )

            print("[INFO] Initializing UMAP reducer...")
            self.reducer = umap.UMAP(n_components=3, random_state=42)

            print("[INFO] Initializing KMeans clusterer...")
            self.cluster_model = KMeans(n_clusters=2, random_state=42)

            print("[SUCCESS] TeamClassifier initialized")
        except Exception as e:
            print(f"[ERROR] TeamClassifier initialization failed: {e}")
            import traceback
            traceback.print_exc()
            self.features_model = None

    def extract_features(self, crops):
        """提取SigLIP特征"""
        if self.features_model is None:
            return None

        pil_crops = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]

        features = []
        for i in range(0, len(pil_crops), self.batch_size):
            batch = pil_crops[i:i+self.batch_size]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.features_model(**inputs)
                embeddings = torch.mean(outputs.last_hidden_state, dim=1).cpu().numpy()
                features.append(embeddings)

        return np.concatenate(features)

    def fit(self, crops):
        """训练分类器"""
        if len(crops) < 10:  # 至少需要10个样本
            return False

        features = self.extract_features(crops)
        if features is None:
            return False

        projections = self.reducer.fit_transform(features)
        self.cluster_model.fit(projections)
        self.fitted = True
        return True

    def predict(self, crops):
        """预测队伍ID"""
        if not self.fitted or len(crops) == 0:
            return np.array([])

        features = self.extract_features(crops)
        if features is None:
            return np.array([])

        projections = self.reducer.transform(features)
        return self.cluster_model.predict(projections)

class UDPReceiver:
    def __init__(self, ip="0.0.0.0", port=1234):
        self.ip = ip
        self.port = port
        self.buffer_size = 65535
        self.sock = None
        self.buffer = bytearray()
        self.initialize_socket()

    def initialize_socket(self):
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            self.sock.setblocking(False)
            self.sock.bind((self.ip, self.port))
            print(f"Success: Listening on IP {self.ip} and Port {self.port}")
        except socket.error as e:
            print(f"Error binding socket: {e}")
            self.sock = None

    def rgb565_to_rgb888(self, rgb565_data):
        rgb888_data = np.zeros((rgb565_data.shape[0], rgb565_data.shape[1], 3), dtype=np.uint8)
        rgb565_data = (rgb565_data >> 8) | (rgb565_data << 8)

        rgb888_data[:, :, 0] = (rgb565_data & 0x1F) * 255 // 31
        rgb888_data[:, :, 1] = ((rgb565_data >> 5) & 0x3F) * 255 // 63
        rgb888_data[:, :, 2] = ((rgb565_data >> 11) & 0x1F) * 255 // 31
        return rgb888_data

    def receive_frame(self):
        if self.sock is None: return None

        try:
            while True:
                try:
                    data, addr = self.sock.recvfrom(self.buffer_size)
                    self.buffer.extend(data)
                except BlockingIOError:
                    break

            while len(self.buffer) > 10:
                if self.buffer[:4] == b'\xf0\x5a\xa5\x0f':
                    expected_frame_size = 480 * 640 * 2
                    total_packet_size = 10 + expected_frame_size

                    if len(self.buffer) >= total_packet_size:
                        fragment_data = self.buffer[10:total_packet_size]
                        rgb565_image = np.frombuffer(fragment_data, dtype=np.uint16).reshape((480, 640))
                        rgb888_image = self.rgb565_to_rgb888(rgb565_image)

                        self.buffer = self.buffer[total_packet_size:]
                        return rgb888_image
                    else:
                        break
                else:
                    start_index = self.buffer.find(b'\xf0\x5a\xa5\x0f')
                    if start_index != -1:
                        self.buffer = self.buffer[start_index:]
                    else:
                        self.buffer = bytearray()
        except Exception:
            pass
        return None

class Detector:
    def __init__(self, weights=str(DEFAULT_WEIGHTS), img_size=320):
        """YOLOv8 检测器 + ByteTrack 追踪器 + 团队分类"""
        self.weights = weights
        self.img_size = img_size
        self.device = 'cpu'
        self.model = None
        self.tracker = None
        self.ball_tracker = None
        self.team_classifier = None
        self.team_classifier_samples = []
        self.team_classification_ready = False

        print(f"[INFO] Loading YOLOv8 model from {self.weights}...")

        try:
            # 加载 YOLOv8 模型
            self.model = YOLO(self.weights)
            self.model.to(device=self.device)
            print("[SUCCESS] YOLOv8 model loaded")

            # 初始化 ByteTrack 追踪器
            print("[INFO] Initializing ByteTrack tracker...")
            self.tracker = sv.ByteTrack(
                minimum_consecutive_frames=3,
                frame_rate=20,
                track_activation_threshold=0.4
            )
            print("[SUCCESS] ByteTrack initialized")

            # 类别映射
            self.class_names = {
                0: 'ball',
                1: 'goalkeeper',
                2: 'player',
                3: 'referee'
            }

            # 检测所有类别（包括球）
            self.target_classes = [0, 1, 2, 3]

            # 添加球追踪器
            print("[INFO] Initializing BallTracker...")
            self.ball_tracker = BallTracker(buffer_size=10)
            print("[SUCCESS] BallTracker initialized")

            # 添加团队分类器
            print("[INFO] Initializing TeamClassifier (this may take a while)...")
            self.team_classifier = TeamClassifier(device=self.device, batch_size=8)

            print(f"[SUCCESS] All components loaded on {self.device}")

        except Exception as e:
            print(f"[ERROR] Detector initialization failed: {e}")
            import traceback
            traceback.print_exc()
            self.model = None
            self.tracker = None

    def predict(self, frame):
        """执行检测和追踪

        Returns:
            results: [[class_name, xyxy, conf, tracker_id, team_id], ...]
            frame: 原始帧
            ball_trajectory: 球的轨迹点数组
        """
        if frame is None or self.model is None:
            return [], frame, np.array([])

        try:
            img0 = frame.copy()

            # YOLOv8 推理
            result = self.model(
                img0,
                imgsz=self.img_size,
                verbose=False,
                conf=0.4,
                iou=0.45
            )[0]

            # 转换为 supervision Detections
            detections = sv.Detections.from_ultralytics(result)

            # 分离球员和球
            players_mask = np.isin(detections.class_id, [1, 2])  # 守门员和球员
            ball_mask = detections.class_id == 0
            referee_mask = detections.class_id == 3

            players = detections[players_mask] if players_mask.any() else sv.Detections.empty()
            balls = detections[ball_mask] if ball_mask.any() else sv.Detections.empty()
            referees = detections[referee_mask] if referee_mask.any() else sv.Detections.empty()

            # 处理球
            ball_trajectory = np.array([])
            if len(balls) > 0:
                ball_center_x = (balls.xyxy[0][0] + balls.xyxy[0][2]) / 2
                ball_center_y = (balls.xyxy[0][1] + balls.xyxy[0][3]) / 2
                ball_xy = np.array([ball_center_x, ball_center_y])
                self.ball_tracker.update(ball_xy)
                ball_trajectory = self.ball_tracker.get_trajectory()

            # 团队分类
            team_ids = np.array([])
            if len(players) > 0:
                # 提取球员裁剪图像
                crops = []
                for xyxy in players.xyxy:
                    x1, y1, x2, y2 = map(int, xyxy)
                    # 边界检查
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(img0.shape[1], x2), min(img0.shape[0], y2)
                    if x2 > x1 and y2 > y1:
                        crop = img0[y1:y2, x1:x2]
                        if crop.size > 0:
                            crops.append(crop)

                # 只在team_classifier可用时进行分类
                if self.team_classifier is not None and self.team_classifier.features_model is not None:
                    # 收集样本用于训练
                    if not self.team_classification_ready and len(crops) > 0:
                        self.team_classifier_samples.extend(crops[:5])  # 每帧最多5个
                        if len(self.team_classifier_samples) >= 50:
                            print("[INFO] Training team classifier...")
                            try:
                                if self.team_classifier.fit(self.team_classifier_samples):
                                    self.team_classification_ready = True
                                    print("[SUCCESS] Team classifier ready")
                            except Exception as e:
                                print(f"[ERROR] Team classifier training failed: {e}")

                    # 预测队伍
                    if self.team_classification_ready and len(crops) > 0:
                        try:
                            team_ids = self.team_classifier.predict(crops)
                        except Exception as e:
                            print(f"[ERROR] Team prediction failed: {e}")
                            team_ids = np.zeros(len(crops), dtype=int)
                    else:
                        team_ids = np.zeros(len(crops), dtype=int)
                else:
                    # team_classifier不可用，全部设为队伍0
                    team_ids = np.zeros(len(crops), dtype=int)

                # 对球员进行追踪
                players = self.tracker.update_with_detections(players)

            # 对裁判进行追踪
            if len(referees) > 0:
                referees = self.tracker.update_with_detections(referees)

            # 合并结果
            results = []

            # 添加球员结果（带team_id）
            team_idx = 0
            for i in range(len(players)):
                xyxy = players.xyxy[i]
                conf = players.confidence[i]
                class_id = players.class_id[i]
                tracker_id = players.tracker_id[i] if players.tracker_id is not None else -1
                team_id = team_ids[team_idx] if team_idx < len(team_ids) else 0
                team_idx += 1

                class_name = self.class_names.get(class_id, 'unknown')
                results.append([class_name, xyxy, conf, tracker_id, team_id])

            # 添加裁判结果（team_id=-1表示裁判）
            for i in range(len(referees)):
                xyxy = referees.xyxy[i]
                conf = referees.confidence[i]
                class_id = referees.class_id[i]
                tracker_id = referees.tracker_id[i] if referees.tracker_id is not None else -1

                class_name = self.class_names.get(class_id, 'unknown')
                results.append([class_name, xyxy, conf, tracker_id, -1])

            # 添加球结果（team_id=-1表示球）
            for i in range(len(balls)):
                xyxy = balls.xyxy[i]
                conf = balls.confidence[i]
                class_id = balls.class_id[i]

                class_name = self.class_names.get(class_id, 'unknown')
                results.append([class_name, xyxy, conf, -1, -1])

            return results, img0, ball_trajectory

        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")
            import traceback
            traceback.print_exc()
            return [], frame, np.array([])

# ================= 多线程架构 =================

frame_queue = Queue(maxsize=1)

class ReceiverThread(QThread):
    """线程1：只负责接收 UDP"""
    def __init__(self):
        super().__init__()
        self.is_running = True
        self.udp_receiver = UDPReceiver(ip="0.0.0.0", port=1234)

    def run(self):
        while self.is_running:
            frame = self.udp_receiver.receive_frame()
            if frame is not None:
                if frame_queue.full():
                    try:
                        frame_queue.get_nowait()
                    except Empty:
                        pass
                frame_queue.put(frame)
            else:
                time.sleep(0.001)

    def stop(self):
        self.is_running = False
        if self.udp_receiver.sock:
            self.udp_receiver.sock.close()
        self.wait()

class ProcessorThread(QThread):
    """线程2：负责 YOLO 检测和 UI 更新"""
    change_pixmap_signal = pyqtSignal(QPixmap)
    stats_signal = pyqtSignal(int, int, dict)

    def __init__(self):
        super().__init__()
        self.is_running = True
        self.detector = None

    def run(self):
        print("[INFO] ProcessorThread starting...")

        try:
            if self.detector is None:
                print("[INFO] Initializing Detector in processor thread...")
                self.detector = Detector()  # 在本线程初始化模型

                if self.detector.model is None:
                    print("[FATAL] Detector initialization failed, thread will exit")
                    return

            print("[INFO] ProcessorThread ready, waiting for frames...")

        except Exception as e:
            print(f"[FATAL] Failed to initialize detector in thread: {e}")
            import traceback
            traceback.print_exc()
            return

        frame_count = 0
        start_time = time.time()

        while self.is_running:
            try:
                frame = frame_queue.get(timeout=1)

                # 获取预测结果
                results, processed_frame, ball_trajectory = self.detector.predict(frame)

                # 先绘制球的轨迹线
                if len(ball_trajectory) > 1:
                    for i in range(len(ball_trajectory) - 1):
                        pt1 = tuple(ball_trajectory[i].astype(int))
                        pt2 = tuple(ball_trajectory[i + 1].astype(int))
                        # 渐变宽度
                        thickness = int(2 + (i + 1) / len(ball_trajectory) * 3)
                        cv2.line(processed_frame, pt1, pt2, (0, 255, 255), thickness)

                # 绘制检测框
                has_detection = False
                max_conf = 0
                player_count = 0
                ball_count = 0

                for res in results:
                    label, xyxy, conf, tracker_id, team_id = res  # 5个元素

                    if conf > max_conf:
                        max_conf = conf
                    has_detection = True

                    if label in ['player', 'goalkeeper']:
                        player_count += 1
                    elif label == 'ball':
                        ball_count += 1

                    # 边界框坐标
                    c1 = (int(xyxy[0]), int(xyxy[1]))
                    c2 = (int(xyxy[2]), int(xyxy[3]))

                    # 确定颜色
                    if label in ['player', 'goalkeeper'] and team_id >= 0:
                        color = TEAM_COLORS.get(team_id, CLASS_COLORS[label])
                    else:
                        color = CLASS_COLORS.get(label, (255, 255, 255))

                    # 绘制矩形
                    cv2.rectangle(processed_frame, c1, c2, color, 2)

                    # 构造标签文本
                    if label == 'ball':
                        text = f"{label} {conf:.2f}"
                    elif tracker_id > 0:
                        text = f"{label} #{tracker_id} {conf:.2f}"
                    else:
                        text = f"{label} {conf:.2f}"

                    # 计算文本尺寸
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

                    # 绘制文本背景
                    cv2.rectangle(
                        processed_frame,
                        (c1[0], c1[1] - th - 10),
                        (c1[0] + tw, c1[1]),
                        color,
                        -1
                    )

                    # 绘制白色文本
                    cv2.putText(
                        processed_frame,
                        text,
                        (c1[0], c1[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

                # 转格式并发送给 UI
                rgb_image = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.change_pixmap_signal.emit(QPixmap.fromImage(qt_image))

                # 统计 FPS
                frame_count += 1
                elapsed = time.time() - start_time
                if elapsed > 1:
                    fps = frame_count / elapsed
                    stats_dict = {
                        'players': player_count,
                        'ball': ball_count,
                        'team_ready': self.detector.team_classification_ready
                    }
                    self.stats_signal.emit(int(fps), int(max_conf * 100), stats_dict)
                    frame_count = 0
                    start_time = time.time()
                elif has_detection:
                    stats_dict = {
                        'players': player_count,
                        'ball': ball_count,
                        'team_ready': self.detector.team_classification_ready
                    }
                    self.stats_signal.emit(frame_count, int(max_conf * 100), stats_dict)

            except Empty:
                continue
            except Exception as e:
                print(f"Process Error: {e}")
                import traceback
                traceback.print_exc()

    def stop(self):
        self.is_running = False
        self.wait()

# ================= UI 组件 =================

class StatCard(QFrame):
    def __init__(self, title, value, unit, color_hex):
        super().__init__()
        self.setStyleSheet("QFrame { background-color: white; border: 1px solid #bdc3c7; border-radius: 5px; }")
        layout = QVBoxLayout(self)

        lbl_title = QLabel(title)
        lbl_title.setStyleSheet("color: #2c3e50; font-size: 14px; border: none;")
        lbl_title.setAlignment(Qt.AlignCenter)

        self.lbl_value = QLabel(f"{value}{unit}")
        self.lbl_value.setStyleSheet(f"color: {color_hex}; font-size: 32px; font-weight: bold; border: none;")
        self.lbl_value.setAlignment(Qt.AlignCenter)

        self.unit = unit
        layout.addWidget(lbl_title)
        layout.addWidget(self.lbl_value)

    def update_val(self, val):
        self.lbl_value.setText(f"{val}{self.unit}")

class ModernButton(QPushButton):
    def __init__(self, text, bg_color):
        super().__init__(text)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(f"""
            QPushButton {{ background-color: {bg_color}; color: white; font-size: 16px; font-weight: bold; border-radius: 5px; padding: 10px 20px; border: none; }}
            QPushButton:hover {{ background-color: {STYLE_CONFIG['accent']}; }}
            QPushButton:disabled {{ background-color: #95a5a6; }}
        """)

# ================= 主窗口 =================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于FPGA的苏超足球比赛分析系统")
        self.resize(1400, 900)
        self.setStyleSheet(f"background-color: {STYLE_CONFIG['bg_light']};")

        self.receiver_thread = None
        self.processor_thread = None
        self.detection_counter = 0

        # 主布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        self.main_layout = QVBoxLayout(central_widget)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        self.create_header()
        self.create_stats_area()
        self.create_content_area()
        self.create_footer()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_clock)
        self.timer.start(1000)

        # 自动启动识别（延迟1秒）
        QTimer.singleShot(1000, self.start_detection)

    def create_header(self):
        header = QFrame()
        header.setFixedHeight(100)
        header.setStyleSheet(f"background-color: {STYLE_CONFIG['primary']}; border: none;")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(30, 0, 30, 0)

        title = QLabel("⚽ 苏超足球比赛分析系统")
        title.setStyleSheet("color: white; font-size: 28px; font-weight: bold;")

        right_box = QWidget()
        r_layout = QHBoxLayout(right_box)
        self.lbl_time = QLabel("00:00")
        self.lbl_time.setStyleSheet(f"color: {STYLE_CONFIG['secondary']}; font-size: 36px; font-weight: bold;")
        r_layout.addWidget(QLabel("2 - 1", styleSheet="color: white; font-size: 32px; font-weight: bold; margin-right: 20px;"))
        r_layout.addWidget(self.lbl_time)

        h_layout.addWidget(title)
        h_layout.addStretch()
        h_layout.addWidget(right_box)
        self.main_layout.addWidget(header)

    def create_stats_area(self):
        area = QWidget()
        layout = QVBoxLayout(area)
        layout.setContentsMargins(20, 20, 20, 10)

        ctrl_bar = QHBoxLayout()
        ctrl_bar.addWidget(QLabel("📊 实时检测状态", styleSheet=f"color: {STYLE_CONFIG['bg_dark']}; font-size: 18px; font-weight: bold;"))
        ctrl_bar.addStretch()

        cards_layout = QHBoxLayout()
        self.card_detections = StatCard("检测目标", 0, "个", STYLE_CONFIG['warning'])
        self.card_fps = StatCard("实时帧率", 0, " FPS", STYLE_CONFIG['success'])
        self.card_conf = StatCard("置信度", 0, "%", STYLE_CONFIG['primary'])
        cards_layout.addWidget(self.card_detections)
        cards_layout.addWidget(self.card_fps)
        cards_layout.addWidget(self.card_conf)

        layout.addLayout(ctrl_bar)
        layout.addLayout(cards_layout)
        self.main_layout.addWidget(area)

    def create_content_area(self):
        content = QWidget()
        layout = QHBoxLayout(content)
        layout.setContentsMargins(20, 0, 20, 10)

        v_frame = QFrame()
        v_frame.setStyleSheet("background-color: white; border: 1px solid #bdc3c7;")
        v_layout = QVBoxLayout(v_frame)
        v_layout.setContentsMargins(0, 0, 0, 0)
        v_layout.addWidget(QLabel("  📷 FPGA 实时视频流", styleSheet=f"background-color: {STYLE_CONFIG['accent']}; color: white; font-weight: bold; height: 40px;"))

        self.lbl_video = QLabel("等待连接...", alignment=Qt.AlignCenter)
        self.lbl_video.setStyleSheet("background-color: #1a1a1a; color: #666; font-size: 20px;")
        self.lbl_video.setScaledContents(True)
        v_layout.addWidget(self.lbl_video)

        right_panel = QWidget()
        right_panel.setFixedWidth(400)
        r_layout = QVBoxLayout(right_panel)
        r_layout.setContentsMargins(0, 0, 0, 0)
        self.txt_ref = self.create_log_box("⚖️ 裁判决策建议", STYLE_CONFIG['primary'])
        self.txt_tac = self.create_log_box("🎯 实时战术分析", STYLE_CONFIG['success'])
        r_layout.addWidget(self.txt_ref)
        r_layout.addWidget(self.txt_tac)

        layout.addWidget(v_frame, stretch=2)
        layout.addWidget(right_panel, stretch=1)
        self.main_layout.addWidget(content)

    def create_log_box(self, title, color):
        frame = QFrame()
        frame.setStyleSheet("background-color: white; border: 1px solid #bdc3c7;")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(QLabel(f"  {title}", styleSheet=f"background-color: {color}; color: white; font-weight: bold; max-height: 40px;"))
        txt = QTextEdit(readOnly=True)
        txt.setStyleSheet("border: none; padding: 10px;")
        layout.addWidget(txt)
        return frame

    def create_footer(self):
        footer = QFrame()
        footer.setFixedHeight(30)
        footer.setStyleSheet(f"background-color: {STYLE_CONFIG['bg_dark']};")
        layout = QHBoxLayout(footer)
        self.status_lbl = QLabel("系统就绪", styleSheet="color: white;")
        layout.addWidget(self.status_lbl)
        self.main_layout.addWidget(footer)

    def update_clock(self):
        self.lbl_time.setText(datetime.now().strftime('%H:%M:%S'))

    def start_detection(self):
        self.status_lbl.setText("正在启动接收线程和处理线程...")

        # 1. 启动接收线程 (收 UDP)
        self.receiver_thread = ReceiverThread()
        self.receiver_thread.start()

        # 2. 启动处理线程 (YOLO 计算)
        self.processor_thread = ProcessorThread()
        self.processor_thread.change_pixmap_signal.connect(self.update_image)
        self.processor_thread.stats_signal.connect(self.update_stats)
        self.processor_thread.start()

        self.status_lbl.setText("系统运行中")

    def stop_detection(self):
        if self.receiver_thread: self.receiver_thread.stop()
        if self.processor_thread: self.processor_thread.stop()
        self.status_lbl.setText("检测已停止")

    def update_image(self, pixmap):
        self.lbl_video.setPixmap(pixmap)

    def update_stats(self, fps, conf, stats_dict):
        self.card_fps.update_val(fps)
        self.card_conf.update_val(conf)

        total = stats_dict.get('players', 0) + stats_dict.get('ball', 0)
        if total > 0:
            self.detection_counter += total
            self.card_detections.update_val(self.detection_counter)

            team_status = "已启用" if stats_dict.get('team_ready', False) else "训练中"
            msg = f"[{datetime.now().strftime('%H:%M:%S')}] 检测到 {stats_dict.get('players', 0)} 名球员，{stats_dict.get('ball', 0)} 个足球 (团队分类: {team_status})"
            self.txt_ref.layout().itemAt(1).widget().append(msg)

    def closeEvent(self, event):
        self.stop_detection()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei UI", 10))
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
