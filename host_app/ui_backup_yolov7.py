import sys
import time
import cv2
import numpy as np
import socket
import torch
import threading
from queue import Queue, Empty
from datetime import datetime

# PyQt5 依赖
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *

# --- 导入 YOLO 相关依赖 (保持引用) ---
try:
    from models.experimental import attempt_load
    from utils.general import check_img_size, non_max_suppression, scale_coords
    from utils.torch_utils import select_device
except ImportError:
    pass 

# ================= 配色方案 (保持 UI 设计) =================
STYLE_CONFIG = {
    'primary': '#1a5490',      # 深蓝
    'secondary': '#f39c12',    # 橙色
    'success': '#27ae60',      # 绿色
    'warning': '#e74c3c',      # 红色
    'bg_dark': '#2c3e50',      # 深灰
    'bg_light': '#ecf0f1',     # 浅灰背景
    'accent': '#3498db'        # 亮蓝
}

# ================= 核心逻辑类 =================

class UDPReceiver:
    def __init__(self, ip="0.0.0.0", port=1234):
        self.ip = ip
        self.port = port
        # 增加内部缓冲区，防止大图拼接时溢出
        self.buffer_size = 65535
        self.sock = None
        self.buffer = bytearray()
        self.initialize_socket()

    def initialize_socket(self):
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            # 【关键修复】极大增加系统级 UDP 接收缓冲区 (4MB)，防止 CPU 忙时丢包
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            self.sock.setblocking(False) 
            self.sock.bind((self.ip, self.port))
            print(f"Success: Listening on IP {self.ip} and Port {self.port}")
        except socket.error as e:
            print(f"Error binding socket: {e}")
            self.sock = None

    def rgb565_to_rgb888(self, rgb565_data):
        # 保持原本正确的位运算逻辑
        rgb888_data = np.zeros((rgb565_data.shape[0], rgb565_data.shape[1], 3), dtype=np.uint8)
        rgb565_data = (rgb565_data >> 8) | (rgb565_data << 8) 
        
        rgb888_data[:, :, 0] = (rgb565_data & 0x1F) * 255 // 31 
        rgb888_data[:, :, 1] = ((rgb565_data >> 5) & 0x3F) * 255 // 63 
        rgb888_data[:, :, 2] = ((rgb565_data >> 11) & 0x1F) * 255 // 31 
        return rgb888_data

    def receive_frame(self):
        if self.sock is None: return None

        try:
            # 循环读取所有积压在网卡缓冲区的数据，直到没有为止
            # 这能有效防止“旧数据”堆积导致的花屏
            while True:
                try:
                    data, addr = self.sock.recvfrom(self.buffer_size)
                    self.buffer.extend(data)
                except BlockingIOError:
                    break # 读完了，退出接收循环

            # 解析帧逻辑
            while len(self.buffer) > 10:
                if self.buffer[:4] == b'\xf0\x5a\xa5\x0f':
                    expected_frame_size = 480 * 640 * 2
                    total_packet_size = 10 + expected_frame_size

                    if len(self.buffer) >= total_packet_size:
                        fragment_data = self.buffer[10:total_packet_size]
                        rgb565_image = np.frombuffer(fragment_data, dtype=np.uint16).reshape((480, 640))
                        rgb888_image = self.rgb565_to_rgb888(rgb565_image)
                        
                        self.buffer = self.buffer[total_packet_size:]
                        return rgb888_image # 返回完整的一帧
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
    def __init__(self, weights='yolov7.pt', img_size=640):
        self.weights = weights
        self.img_size = img_size
        # 【关键修复】强制使用 CPU，防止寻找 GPU 导致的报错或卡顿
        self.device = torch.device('cpu') 
        print(f"Loading YOLOv7 on {self.device}...")
        
        try:
            self.model = attempt_load(self.weights, map_location=self.device)
            self.model.float() # CPU 上使用 float32
            self.names = self.model.module.names if hasattr(self.model, 'module') else self.model.names
        except Exception as e:
            print(f"Model Load Error: {e}")
            self.model = None

    def predict(self, frame):
        if frame is None or self.model is None: return [], frame
        try:
            img0 = frame.copy() 
            img = cv2.resize(img0, (self.img_size, self.img_size))
            img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB
            img = np.ascontiguousarray(img)

            img = torch.from_numpy(img).to(self.device)
            img = img.float()
            img /= 255.0
            if img.ndimension() == 3: img = img.unsqueeze(0)

            # 推理
            with torch.no_grad():
                pred = self.model(img, augment=False)[0]
                # 参数调整：适当提高置信度阈值，减少误报，加快 CPU 后处理
                pred = non_max_suppression(pred, 0.4, 0.45)

            results = []
            for det in pred:
                if len(det):
                    det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()
                    for *xyxy, conf, cls in reversed(det):
                        label = f'{self.names[int(cls)]}'
                        results.append([label, xyxy, conf.item()])
            return results, img0
        except Exception as e:
            print(f"Prediction Error: {e}")
            return [], frame

# ================= 多线程架构 (解决 CPU 瓶颈的核心) =================

# 用于在接收线程和检测线程之间传递最新的帧
# maxsize=1 意味着如果检测线程忙，新来的帧会覆盖旧帧，确保永远只处理最新的
frame_queue = Queue(maxsize=1) 

class ReceiverThread(QThread):
    """线程1：只负责接收 UDP，绝不进行耗时操作"""
    def __init__(self):
        super().__init__()
        self.is_running = True
        self.udp_receiver = UDPReceiver(ip="0.0.0.0", port=1234)

    def run(self):
        while self.is_running:
            # 只要有数据就死命收，保证 UDP 缓冲区不炸
            frame = self.udp_receiver.receive_frame()
            if frame is not None:
                # 放入队列，如果队列满了(检测线程在忙)，就清空旧的放新的
                if frame_queue.full():
                    try:
                        frame_queue.get_nowait()
                    except Empty:
                        pass
                frame_queue.put(frame)
            else:
                # 极短的休眠，避免死循环占用 100% CPU 导致 GUI 卡死
                time.sleep(0.001)

    def stop(self):
        self.is_running = False
        if self.udp_receiver.sock:
            self.udp_receiver.sock.close()
        self.wait()

class ProcessorThread(QThread):
    """线程2：负责 YOLO 检测和 UI 更新"""
    change_pixmap_signal = pyqtSignal(QPixmap)
    stats_signal = pyqtSignal(int, int, bool) 

    def __init__(self):
        super().__init__()
        self.is_running = True
        self.detector = None

    def run(self):
        if self.detector is None:
            self.detector = Detector() # 在本线程初始化模型

        frame_count = 0
        start_time = time.time()

        while self.is_running:
            try:
                # 从队列获取最新的一帧，超时 1秒防止死锁
                frame = frame_queue.get(timeout=1)
                
                # 开始处理
                results, processed_frame = self.detector.predict(frame)
                
                # 绘图
                has_fall = False
                max_conf = 0
                for res in results:
                    label, xyxy, conf = res
                    if conf > max_conf: max_conf = conf
                    if label == 'fall': has_fall = True
                    
                    c1, c2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
                    color = (0, 0, 255) if label == 'fall' else (255, 0, 0)
                    cv2.rectangle(processed_frame, c1, c2, color, 2)
                    cv2.putText(processed_frame, f"{label} {conf:.2f}", (c1[0], c1[1]-5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # 转格式并发送给 UI
                rgb_image = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.change_pixmap_signal.emit(QPixmap.fromImage(qt_image))

                # 统计 FPS (这是真实的检测处理 FPS)
                frame_count += 1
                elapsed = time.time() - start_time
                if elapsed > 1:
                    fps = frame_count / elapsed
                    self.stats_signal.emit(int(fps), int(max_conf * 100), has_fall)
                    frame_count = 0
                    start_time = time.time()
                elif has_fall:
                     self.stats_signal.emit(frame_count, int(max_conf * 100), True)

            except Empty:
                continue # 队列空，继续等待
            except Exception as e:
                print(f"Process Error: {e}")

    def stop(self):
        self.is_running = False
        self.wait()

# ================= UI 组件 (保持不变) =================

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
        self.setWindowTitle("基于FPGA的苏超足球比赛分析系统 - 智能决策支持 (YOLO版 - CPU优化)")
        self.resize(1400, 900)
        self.setStyleSheet(f"background-color: {STYLE_CONFIG['bg_light']};")
        
        self.receiver_thread = None
        self.processor_thread = None
        self.fall_counter = 0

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
        ctrl_bar.addWidget(QLabel("📊 实时检测控制", styleSheet=f"color: {STYLE_CONFIG['bg_dark']}; font-size: 18px; font-weight: bold;"))
        ctrl_bar.addStretch()
        
        self.btn_start = ModernButton("▶ 开始识别", STYLE_CONFIG['success'])
        self.btn_stop = ModernButton("⏹ 停止识别", STYLE_CONFIG['warning'])
        self.btn_stop.setEnabled(False)
        self.btn_start.clicked.connect(self.start_detection)
        self.btn_stop.clicked.connect(self.stop_detection)
        
        ctrl_bar.addWidget(self.btn_start)
        ctrl_bar.addWidget(self.btn_stop)
        
        cards_layout = QHBoxLayout()
        self.card_fall = StatCard("摔倒检测", 0, "次", STYLE_CONFIG['warning'])
        self.card_fps = StatCard("实时帧率", 0, " FPS", STYLE_CONFIG['success'])
        self.card_conf = StatCard("置信度", 0, "%", STYLE_CONFIG['primary'])
        cards_layout.addWidget(self.card_fall)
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
        v_layout.addWidget(QLabel("  📷 FPGA 实时视频流 (CPU Mode)", styleSheet=f"background-color: {STYLE_CONFIG['accent']}; color: white; font-weight: bold; height: 40px;"))
        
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
        self.status_lbl = QLabel("系统就绪 - CPU模式", styleSheet="color: white;")
        layout.addWidget(self.status_lbl)
        self.main_layout.addWidget(footer)

    def update_clock(self):
        self.lbl_time.setText(datetime.now().strftime('%H:%M:%S'))

    def start_detection(self):
        self.status_lbl.setText("正在启动接收线程和处理线程 (CPU)...")
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        
        # 1. 启动接收线程 (收 UDP)
        self.receiver_thread = ReceiverThread()
        self.receiver_thread.start()

        # 2. 启动处理线程 (YOLO 计算)
        self.processor_thread = ProcessorThread()
        self.processor_thread.change_pixmap_signal.connect(self.update_image)
        self.processor_thread.stats_signal.connect(self.update_stats)
        self.processor_thread.start()

    def stop_detection(self):
        if self.receiver_thread: self.receiver_thread.stop()
        if self.processor_thread: self.processor_thread.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.status_lbl.setText("检测已停止")

    def update_image(self, pixmap):
        self.lbl_video.setPixmap(pixmap)

    def update_stats(self, fps, conf, is_fall):
        self.card_fps.update_val(fps)
        self.card_conf.update_val(conf)
        if is_fall:
            self.fall_counter += 1
            self.card_fall.update_val(self.fall_counter)
            msg = f"[{datetime.now().strftime('%H:%M:%S')}] ⚠️ 摔倒检测！"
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