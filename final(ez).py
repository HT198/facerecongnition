import os
import cv2
import sys
import dlib
import pickle
import datetime
import numpy as np
import face_recognition
from PyQt6.QtCore import QTimer, Qt
from PIL import Image, ImageDraw, ImageFont
from PyQt6.QtGui import QImage, QPixmap, QFont
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QMessageBox)
# 全局变量
cap = None  # 摄像头
detector = None  # 人脸检测
timer = None  # 定时更新视频帧
video_label = None  # 视频标签
actual_width = 0
actual_height = 0  # 摄像头实际分辨率

# 中央检测框参数
CENTER_BOX_RATIO = 0.85  # 中央框占屏幕宽度的比例
center_box = None  # 中央框坐标(x1, y1, x2, y2)
CENTER_BOX_COLOR = (255, 204, 102)  # 颜色

# 自动拍照参数
face_detected_start_time = None  # 人脸进入中央框的起始时间
face_continuous_time = 1.5  # 人脸需在中央框内停留的时间(秒)
is_timing = False  # 计时状态
auto_capture_enabled = True  # 自动拍照启用状态

# 人脸识别与签到统计变量
known_face_encodings = []
known_face_names = []
total_names = []  # 总名单（来自name.txt）
attended_names = set()  # 已签到名单（去重）

# 文件路径
encodings_file_fix = r'face_encodings_fix.pkl'
result_file = r'recognition_results.txt'
result_image_dir = r'result'
name_file = "name.txt"  # 根目录下的名单文件

# 中文字体路径
FONT_PATH = "simsun.ttc"


# ————————签到名单处理————————
def load_name_list():
    """读取根目录下的name.txt获取总名单"""
    global total_names
    try:
        if not os.path.exists(name_file):
            # 若文件不存在则创建空文件
            with open(name_file, 'w', encoding='utf-8') as f:
                pass
            QMessageBox.warning(None, "提示", f"未找到名单文件{name_file}，已自动创建空文件，请添加名单后重启程序")

        with open(name_file, 'r', encoding='utf-8') as f:
            # 读取并去除空行和空格
            total_names = [line.strip() for line in f.readlines() if line.strip()]
        print(f"成功加载名单，共{len(total_names)}人")
    except Exception as e:
        QMessageBox.critical(None, "名单加载错误", f"读取名单文件失败：{str(e)}")
        total_names = []


def update_attendance(name):
    """更新签到状态（仅当名字在总名单中且未签到过时）"""
    if name in total_names and name not in attended_names:
        attended_names.add(name)
        return True
    return False


# ————————判断人脸是否在中央框内————————
def is_face_in_center(frame, face):
    global center_box
    if center_box is None:
        h, w = frame.shape[:2]
        box_size = int(min(w, h) * CENTER_BOX_RATIO)
        x1 = (w - box_size) // 2
        y1 = (h - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size
        center_box = (x1, y1, x2, y2)
    x1_box, y1_box, x2_box, y2_box = center_box
    return (face.left() >= x1_box and
            face.top() >= y1_box and
            face.right() <= x2_box and
            face.bottom() <= y2_box)


# 在图像上绘制中文字符
def draw_chinese_text(img, text, position, font_size=12, color=(0, 255, 0)):
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype(FONT_PATH, font_size)
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ————————初始化————————
def init_camera():
    global cap, detector, actual_width, actual_height
    detector = dlib.get_frontal_face_detector()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not cap.isOpened():
        show_error("错误", "无法打开摄像头")
        sys.exit(-1)
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"摄像头实际分辨率:{actual_width}x{actual_height}")
    init_face_recognition()


def init_face_recognition():
    global known_face_encodings, known_face_names
    # 先加载签到名单
    load_name_list()
    # 加载人脸特征模型
    known_face_encodings, known_face_names = load_face_encodings(encodings_file_fix)
    if known_face_encodings is None or known_face_names is None:
        print("未找到特征模型，重新生成...")
        photo_folder_fix = r'照片'
        known_face_encodings, known_face_names = load_known_faces(photo_folder_fix)
        save_face_encodings(known_face_encodings, known_face_names, encodings_file_fix)
        print("特征模型已保存。")


# ————————GUI————————
def create_gui(window):
    global video_label, timer, manual_capture_button, timer_label, attendance_label
    # 字体设置
    font = QFont()
    font.setFamily("SimHei")
    font.setPointSize(10)
    window.setFont(font)

    # 窗口基本设置
    window.setWindowTitle('人脸识别签到系统')
    window.setGeometry(100, 100, 800, 650)  # 增加高度容纳新标签

    # 中央部件与布局
    central_widget = QWidget()
    window.setCentralWidget(central_widget)
    main_layout = QVBoxLayout(central_widget)

    # 视频显示标签
    video_label = QLabel(window)
    video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    video_label.setText("等待摄像头连接...")
    main_layout.addWidget(video_label)

    # 签到统计标签（新增）
    attendance_label = QLabel(window)
    attendance_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    attendance_label.setFont(QFont("SimHei", 12))
    attendance_label.setStyleSheet("color: #2E7D32;")
    update_attendance_label()  # 初始更新
    main_layout.addWidget(attendance_label)

    # 计时显示标签
    timer_label = QLabel(window)
    timer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    timer_label.setText("自动拍照:已启用 (人脸在框内停留3秒后自动拍照)")
    main_layout.addWidget(timer_label)

    # 按钮布局
    button_layout = QHBoxLayout()
    # 手动拍照按钮
    manual_capture_button = QPushButton('手动拍照', window)
    manual_capture_button.setFont(QFont("SimHei", 14))
    manual_capture_button.setStyleSheet("background-color:#39C5BB;color:white;")
    manual_capture_button.setFixedSize(150, 40)
    manual_capture_button.clicked.connect(manual_capture_image)
    button_layout.addWidget(manual_capture_button, alignment=Qt.AlignmentFlag.AlignLeft)

    # 退出按钮
    exit_button = QPushButton('退出', window)
    exit_button.setFont(QFont("SimHei", 14))
    exit_button.setStyleSheet("background-color:#F44336;color:white;")
    exit_button.setFixedSize(150, 40)
    exit_button.clicked.connect(window.close)
    button_layout.addWidget(exit_button, alignment=Qt.AlignmentFlag.AlignRight)

    main_layout.addLayout(button_layout)

    # 定时更新
    timer = QTimer(window)
    timer.timeout.connect(update_frame)
    timer.start(30)


def update_attendance_label():
    """更新签到统计标签显示"""
    total = len(total_names)
    attended = len(attended_names)
    absent = total - attended
    attendance_label.setText(
        f"签到统计: 总人数 {total} 人 | 已到 {attended} 人 | 未到 {absent} 人"
    )


# ————————拍照与识别函数————————
def update_frame():
    global cap, detector, video_label, face_detected_start_time, is_timing, auto_capture_enabled, center_box
    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)  # 镜像处理

        # 绘制中央检测框
        h, w = frame.shape[:2]
        box_size = int(min(w, h) * CENTER_BOX_RATIO)
        x1 = (w - box_size) // 2
        y1 = (h - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size
        center_box = (x1, y1, x2, y2)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), CENTER_BOX_COLOR, 3)
        alpha = 0.8
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        frame = draw_chinese_text(frame, "请将人脸置于框内（自动拍照需在此区域）", (x1, y1 - 30), 16, CENTER_BOX_COLOR)

        # 人脸检测与绘制
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detector(rgb_frame)
        face_in_center = any(is_face_in_center(frame, face) for face in faces)

        for face in faces:
            x, y, w_face, h_face = face.left(), face.top(), face.width(), face.height()
            if is_face_in_center(frame, face):
                cv2.rectangle(frame, (x, y), (x + w_face, y + h_face), (0, 255, 0), 2)
            else:
                cv2.rectangle(frame, (x, y), (x + w_face, y + h_face), (0, 0, 255), 2)
                # 手动拍照无需提示移至中央框，仅自动拍照需要
                if auto_capture_enabled:
                    frame = draw_chinese_text(frame, "自动拍照需移至中央框", (x, y - 30), 14, (0, 0, 255))

        # 自动拍照逻辑
        if auto_capture_enabled:
            if face_in_center:
                if not is_timing:
                    face_detected_start_time = datetime.datetime.now()
                    is_timing = True
                    timer_label.setText(f"自动拍照:计时开始 ({face_continuous_time}秒后拍照)")
                else:
                    elapsed = (datetime.datetime.now() - face_detected_start_time).total_seconds()
                    remaining = max(0, face_continuous_time - elapsed)
                    timer_label.setText(f"自动拍照:人脸在框内 {elapsed:.1f}秒 ({remaining:.1f}秒后拍照)")
                    if elapsed >= face_continuous_time:
                        capture_image()
                        is_timing = False
                        timer_label.setText("自动拍照:已拍照,等待下一次检测")
            else:
                if is_timing:
                    is_timing = False
                    timer_label.setText("自动拍照:人脸离开中央框,计时重置")
                else:
                    timer_label.setText("自动拍照:等待人脸进入中央框 (需停留3秒)")

        # 显示处理
        display_size = (780, 500)
        frame = cv2.resize(frame, display_size)
        frame = draw_chinese_text(frame, "人脸检测识别系统", (10, 30), 20, (0, 255, 255))
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).rgbSwapped()
        video_label.setPixmap(QPixmap.fromImage(q_img))


def manual_capture_image():
    global auto_capture_enabled, is_timing, cap
    # 取消人脸位置检查，直接执行拍照
    auto_capture_enabled = False  # 临时禁用自动拍照
    is_timing = False  # 重置计时
    manual_capture_button.setText("正在拍照...")
    manual_capture_button.setStyleSheet("background-color:#607D8B;color:white;")

    # 执行拍照（无需检查人脸位置）
    capture_image()

    # 恢复自动拍照
    auto_capture_enabled = True
    manual_capture_button.setText("手动拍照")
    manual_capture_button.setStyleSheet("background-color:#39C5BB;color:white;")
    timer_label.setText("自动拍照:已启用 (人脸在框内停留1.8秒后自动拍照)")


def capture_image():
    global cap, detector
    ret, frame = cap.read()
    if not ret:
        show_error("错误", "无法捕获图像")
        return
    frame = cv2.flip(frame, 1)  # 镜像处理

    # 检测所有人脸（不限制中央框，仅用于后续识别）
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector(rgb_frame)
    # 手动拍照时允许无人脸（直接保存画面）
    valid_faces = [face for face in faces]  # 不筛选中央框内的人脸

    # 保存照片
    desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")
    photo_dir = os.path.join(desktop_path, "photo")
    os.makedirs(photo_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(photo_dir, f"face_{timestamp}.jpg")
    cv2.imwrite(file_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 100])

    # 识别所有检测到的人脸（无论是否在中央框）
    recognize_only_center_faces(file_path, frame, valid_faces)


def recognize_only_center_faces(image_path, original_frame, valid_faces):
    global known_face_encodings, known_face_names
    try:
        rgb_frame = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
        face_encodings = []
        face_locations = []
        for face in valid_faces:
            top, right, bottom, left = face.top(), face.right(), face.bottom(), face.left()
            face_locations.append((top, right, bottom, left))
            # 提取人脸编码（即使不在中央框）
            face_encoding = face_recognition.face_encodings(rgb_frame, [(top, right, bottom, left)])[0]
            face_encodings.append(face_encoding)

        # 人脸识别
        results = []
        new_attended = False  # 标记是否有新签到人员
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
                confidence = 1 - face_distances[best_match_index]
                # 检查是否为新签到（在总名单中且未签到）
                if update_attendance(name):
                    new_attended = True
            else:
                confidence = 0
            results.append((name, confidence))

        # 若有新签到，更新显示
        if new_attended:
            update_attendance_label()

        # 绘制识别结果（所有检测到的人脸）
        pil_image = Image.fromarray(rgb_frame)
        draw = ImageDraw.Draw(pil_image)
        try:
            font = ImageFont.truetype(FONT_PATH, 30)
        except:
            font = ImageFont.load_default()

        for i, (top, right, bottom, left) in enumerate(face_locations):
            name, confidence = results[i] if i < len(results) else ("Unknown", 0)
            draw.rectangle(((left, top), (right, bottom)), outline=(0, 255, 0), width=5)
            text = f"{name}:{confidence:.2f}"
            text_bbox = draw.textbbox((0, 0), text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            draw.rectangle(((right - text_width - 10, top), (right, top + text_height + 10)),
                           fill=(0, 255, 0), outline=(0, 255, 0))
            draw.text((right - text_width - 20, top + 20), text, fill=(255, 255, 255), font=font)

        del draw

        # 保存识别结果
        os.makedirs(result_image_dir, exist_ok=True)
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        output_path = os.path.join(result_image_dir, f"{name}_recognized{ext}")
        pil_image.save(output_path)

        # 保存结果到文件
        if results:
            print(f"识别结果已保存到{output_path}")
            save_results_to_file(results, result_file)
        else:
            print(f"识别结果已保存到{output_path},未检测到有效人脸")

        # 显示识别结果
        if results:
            capture_method = "手动" if not auto_capture_enabled else "自动"
            message = "\n".join([f"识别结果 {i + 1}:\n姓名:{name}\n置信度:{confidence:.2f}"
                                 for i, (name, confidence) in enumerate(results)])
            message += f"\n\n拍照方式:{capture_method}"
            QMessageBox.information(None, "人脸识别结果", message)
        else:
            capture_method = "手动" if not auto_capture_enabled else "自动"
            QMessageBox.information(None, "人脸识别结果",
                                    f"未检测到人脸\n拍照方式:{capture_method}")

    except Exception as e:
        print(f"人脸识别过程中出错: {str(e)}")
        QMessageBox.critical(None, "识别错误", f"人脸识别过程中出错: {str(e)}")


# ————————模型训练与文件处理————————
def load_known_faces(folder_path):
    known_face_encodings = []
    known_face_names = []
    student_folders = [os.path.join(folder_path, student) for student in os.listdir(folder_path) if
                       os.path.isdir(os.path.join(folder_path, student))]
    total_students = len(student_folders)
    for i, student_folder in enumerate(student_folders, start=1):
        student_name = os.path.basename(student_folder)
        image_files = [os.path.join(student_folder, filename) for filename in os.listdir(student_folder) if
                       filename.endswith(('.png', '.jpg', '.jpeg'))]
        total_images = len(image_files)
        for j, image_path in enumerate(image_files, start=1):
            image = face_recognition.load_image_file(image_path)
            face_encodings = face_recognition.face_encodings(image)
            if face_encodings:
                face_encoding = face_encodings[0]
                known_face_encodings.append(face_encoding)
                known_face_names.append(student_name)
            progress = (i - 1 + j / total_images) / total_students * 100
            if face_encodings:
                message = f"训练进度:{progress:.2f}%,学生姓名{student_name}"
            else:
                message = f"训练进度:{progress:.2f}%,学生姓名:{student_name},未检测到人脸"
            print(message, end="\r", flush=True)
    print("训练完成!")
    return known_face_encodings, known_face_names


def save_face_encodings(encodings, names, file_path):
    data = {"encodings": encodings, "names": names}
    with open(file_path, "wb") as f:
        pickle.dump(data, f)


def load_face_encodings(file_path):
    try:
        with open(file_path, "rb") as f:
            data = pickle.load(f)
        return data["encodings"], data["names"]
    except FileNotFoundError:
        return None, None


def save_results_to_file(results, file_path):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    capture_method = "手动" if not auto_capture_enabled else "自动"
    with open(file_path, 'a', encoding='utf-8') as f:
        for i, (name, confidence) in enumerate(results):
            # 标记是否已签到
            attended_status = "已签到" if name in attended_names else "未签到"
            f.write(
                f"学生姓名:{name},比对时间:{now},置信度:{confidence:.2f}, "
                f"拍照方式:{capture_method},签到状态:{attended_status}\n"
            )


def show_error(title, message):
    QMessageBox.critical(None, title, message)


def cleanup_resources():
    global cap, timer
    if cap and cap.isOpened():
        cap.release()
    if timer:
        timer.stop()


if __name__ == "__main__":
    if not os.path.exists(FONT_PATH):
        print(f"警告:未找到中文字体文件 {FONT_PATH},将使用系统默认字体")
        FONT_PATH = "C:/Windows/Fonts/simhei.ttf"
    app = QApplication(sys.argv)
    window = QMainWindow()
    init_camera()
    create_gui(window)
    window.destroyed.connect(cleanup_resources)
    window.show()
    sys.exit(app.exec())