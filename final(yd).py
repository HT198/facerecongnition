import os
import cv2
import sys
import dlib
import pickle
import datetime
import numpy as np
import face_recognition
from imutils import face_utils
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

# 自动拍照
face_detected_time = None  # 第一次检测到人脸时间
face_continuous_time = 0.1
is_timing = False  # 计时状态
auto_capture_enabled = True  # 自动拍照启用状态

# 人脸识别全局变量
known_face_encodings = []
known_face_names = []
# 后续根据需要修改文件保存路径
encodings_file_fix = r'C:/Users/Admin/Desktop/facetest/face_encodings_fix.pkl'
result_file = r'C:/Users/Admin/Desktop/facetest/recognition_results.txt'
result_image_dir = r'C:/Users/Admin/Desktop/result'

# 眼动追踪相关
predictor = None  # 面部特征点预测器
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]  # 左眼特征点索引
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]  # 右眼特征点索引
EYE_THRESHOLD = 40  # 眼睛阈值处理参数
BLUR_KERNEL = (7, 7)  # 高斯模糊核大小
FONT_PATH = "simsun.ttc"  # 中文字体文件路径
last_pupil_positions = None  # 上一帧瞳孔位置
eye_movement_detected = False  # 是否检测到眼动
eye_movement_start_time = None  # 眼动开始时间
non_live_face_count = 0  # 非真人脸计数
non_live_face_threshold = 2  # 非真人脸阈值


# ————————判断人脸是否在中央框内————————
def is_face_in_center(frame, face):
    global center_box
    if center_box is None:
        # 初始化中央框(固定在正中央)
        h, w = frame.shape[:2]
        box_size = int(min(w, h) * CENTER_BOX_RATIO)
        # 计算正中央坐标
        x1 = (w - box_size) // 2
        y1 = (h - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size
        center_box = (x1, y1, x2, y2)
    x1_box, y1_box, x2_box, y2_box = center_box
    # 检查人脸是否完全在框内
    return (face.left() >= x1_box and
            face.top() >= y1_box and
            face.right() <= x2_box and
            face.bottom() <= y2_box)


# ————————眼球追踪————————
# 预处理眼睛图像以增强瞳孔特征
def preprocess_eye(image):
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    _, threshold = cv2.threshold(blur, EYE_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    return threshold


# 检测瞳孔位置
def detect_pupil(eye_image, threshold):
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None
    pupil_contour = max(contours, key=lambda cnt: cv2.contourArea(cnt))
    M = cv2.moments(pupil_contour)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy)


# 根据瞳孔位置判断视线方向
def get_gaze_direction(eye_width, eye_height, pupil_center):
    if pupil_center is None:
        return "未知"
    cx, cy = pupil_center
    norm_x = cx / eye_width
    norm_y = cy / eye_height
    horizontal = "中"
    if norm_x < 0.35:
        horizontal = "左"
    elif norm_x > 0.65:
        horizontal = "右"
    vertical = "中"
    if norm_y < 0.35:
        vertical = "上"
    elif norm_y > 0.65:
        vertical = "下"
    return f"{vertical}→{horizontal}"


# 在图像上绘制中文字符
def draw_chinese_text(img, text, position, font_size=12, color=(0, 255, 0)):
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(FONT_PATH, font_size)
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# 检测眼动
def detect_eye_movement(current_positions, previous_positions):
    if previous_positions is None or current_positions is None:
        return False
    left_current, right_current = current_positions
    left_previous, right_previous = previous_positions
    # 计算左右眼瞳孔位置变化
    left_movement = 0
    right_movement = 0
    if left_current and left_previous:
        left_movement = np.sqrt((left_current[0] - left_previous[0]) ** 2 + (left_current[1] - left_previous[1]) ** 2)
    if right_current and right_previous:
        right_movement = np.sqrt(
            (right_current[0] - right_previous[0]) ** 2 + (right_current[1] - right_previous[1]) ** 2)
    # 只要有一只眼睛的移动超过阈值,就认为检测到眼动
    return left_movement > 5 or right_movement > 5  # 眼动阈值设为5像素


# ————————初始化————————
# 初始化摄像头,设置并获取像素
def init_camera():
    global cap, detector, actual_width, actual_height, predictor
    detector = dlib.get_frontal_face_detector()
    # 初始化面部特征点预测器
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    cap = cv2.VideoCapture(0)  # 打开摄像头(设备ID为0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)  # 设置摄像头捕获的帧宽度为1920像素
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)  # 设置摄像头捕获的帧高度为1080像素
    # 检查摄像头是否成功打开
    if not cap.isOpened():
        show_error("错误", "无法打开摄像头")
        sys.exit(-1)
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)  # 获取摄像头实际支持的帧宽度
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)  # 获取摄像头实际支持的帧高度
    print(f"摄像头实际分辨率:{actual_width}x{actual_height}")  # 输出实际分辨率
    # 初始化人脸识别模型
    init_face_recognition()


# 读取已有模型,没有则进行训练
def init_face_recognition():
    global known_face_encodings, known_face_names
    # 加载特征模型
    known_face_encodings, known_face_names = load_face_encodings(encodings_file_fix)
    if known_face_encodings is None or known_face_names is None:
        print("未找到特征模型，重新生成...")
        photo_folder_fix = r'C:/Users/Admin/Desktop/facetest/照片'
        known_face_encodings, known_face_names = load_known_faces(photo_folder_fix)
        save_face_encodings(known_face_encodings, known_face_names, encodings_file_fix)
        print("特征模型已保存。")


# ————————GUI————————
# 设置窗口的标签和字体
def create_gui(window):
    global video_label, timer, manual_capture_button, timer_label, eye_status_label
    # 字体设置为黑体,大小为10点
    font = QFont()
    font.setFamily("SimHei")
    font.setPointSize(10)
    window.setFont(font)
    # 设置窗口标题和初始位置、大小
    window.setWindowTitle('人脸识别签到')
    window.setGeometry(100, 100, 800, 600)  # 参数(x,y,width,height)
    # 创建中央部件,作为窗口
    central_widget = QWidget()
    window.setCentralWidget(central_widget)
    main_layout = QVBoxLayout(central_widget)  # 创建垂直布局管理器,排列界面按钮
    # 创建视频显示标签,用于显示摄像头捕获的画面
    video_label = QLabel(window)
    video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)  # 内容居中显示
    video_label.setText("等待摄像头连接...")  # 启动文本
    main_layout.addWidget(video_label)  # 将标签添加到垂直布局中
    button_layout = QHBoxLayout()  # 创建水平布局管理器,用于排列按钮
    # 手动拍照
    manual_capture_button = QPushButton('手动拍照', window)  # 文本
    manual_capture_button.setFont(QFont("SimHei", 14))  # 字体
    manual_capture_button.setStyleSheet("background-color:#39C5BB;color:white;")  # 背景
    manual_capture_button.setFixedSize(150, 40)  # 大小
    manual_capture_button.clicked.connect(manual_capture_image)  # 连接点击事件
    button_layout.addWidget(manual_capture_button, alignment=Qt.AlignmentFlag.AlignLeft)  # 左侧布局
    # 退出
    exit_button = QPushButton('退出', window)  # 文本
    exit_button.setFont(QFont("SimHei", 14))  # 字体
    exit_button.setStyleSheet("background-color:#F44336;color:white;")  # 背景
    exit_button.setFixedSize(150, 40)  # 大小
    exit_button.clicked.connect(window.close)  # 连接关闭事件
    button_layout.addWidget(exit_button, alignment=Qt.AlignmentFlag.AlignRight)  # 右侧布局
    # 计时显示
    timer_label = QLabel(window)
    timer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    timer_label.setText("自动拍照:已启用")
    main_layout.addWidget(timer_label)
    # 眼动状态标签
    eye_status_label = QLabel(window)
    eye_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    eye_status_label.setText("眼动状态: 未检测到眼动")
    main_layout.addWidget(eye_status_label)
    main_layout.addLayout(button_layout)  # 将按钮布局添加到主垂直布局中
    # 定时更新视频帧
    timer = QTimer(window)
    timer.timeout.connect(update_frame)  # 连接更新帧事件
    timer.start(30)  # 30毫秒触发一次


# ————————拍照与识别函数————————
# 读取摄像头画面,绘制人脸框
def update_frame():
    global cap, detector, video_label, face_detected_time, is_timing, auto_capture_enabled
    global last_pupil_positions, eye_movement_detected, eye_movement_start_time, non_live_face_count, center_box
    ret, frame = cap.read()
    if ret:
        # 绘制固定在正中央的正方形框
        h, w = frame.shape[:2]
        box_size = int(min(w, h) * CENTER_BOX_RATIO)
        # 计算正中央坐标(确保始终在中心位置)
        x1 = (w - box_size) // 2
        y1 = (h - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size
        center_box = (x1, y1, x2, y2)
        # 绘制带透明度的框
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), CENTER_BOX_COLOR, 3)
        alpha = 0.8  # 透明度
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        # 添加提示文字
        frame = draw_chinese_text(frame, "请将人脸置于框内", (x1, y1 - 30), 16, CENTER_BOX_COLOR)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detector(rgb_frame)
        # 重置眼动检测状态
        current_pupil_positions = (None, None)
        current_eye_movement = False
        face_in_center = False
        for face in faces:
            # 检查人脸是否在中央框内
            if is_face_in_center(frame, face):
                face_in_center = True
                x, y, w, h = face.left(), face.top(), face.width(), face.height()
                # 中央框内的人脸用绿色框标记
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            else:
                # 中央框外的人脸用红色框标记
                x, y, w, h = face.left(), face.top(), face.width(), face.height()
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                frame = draw_chinese_text(frame, "请将人脸移至中央框内", (x, y - 30), 14, (0, 0, 255))
            # 获取面部特征点
            shape = predictor(rgb_frame, face)
            shape = face_utils.shape_to_np(shape)
            # 提取左眼区域
            left_eye_pts = shape[lStart:lEnd]
            x1_eye, y1_eye, w1_eye, h1_eye = cv2.boundingRect(left_eye_pts)
            left_eye_img = frame[y1_eye:y1_eye + h1_eye, x1_eye:x1_eye + w1_eye].copy()
            # 提取右眼区域
            right_eye_pts = shape[rStart:rEnd]
            x2_eye, y2_eye, w2_eye, h2_eye = cv2.boundingRect(right_eye_pts)
            right_eye_img = frame[y2_eye:y2_eye + h2_eye, x2_eye:x2_eye + w2_eye].copy()
            # 处理左眼
            left_pupil = None
            if left_eye_img.size > 0:
                left_thresh = preprocess_eye(left_eye_img)
                left_pupil = detect_pupil(left_eye_img, left_thresh)
                if left_pupil:
                    gx, gy = x1_eye + left_pupil[0], y1_eye + left_pupil[1]
                    cv2.circle(frame, (gx, gy), 3, (0, 0, 255), -1)
                    left_dir = get_gaze_direction(w1_eye, h1_eye, left_pupil)
                    frame = draw_chinese_text(frame, f"左:{left_dir}", (x1_eye, y1_eye - 20), 14)
            # 处理右眼
            right_pupil = None
            if right_eye_img.size > 0:
                right_thresh = preprocess_eye(right_eye_img)
                right_pupil = detect_pupil(right_eye_img, right_thresh)
                if right_pupil:
                    gx, gy = x2_eye + right_pupil[0], y2_eye + right_pupil[1]
                    cv2.circle(frame, (gx, gy), 3, (0, 0, 255), -1)
                    right_dir = get_gaze_direction(w2_eye, h2_eye, right_pupil)
                    frame = draw_chinese_text(frame, f"右:{right_dir}", (x2_eye, y2_eye - 20), 14)
            # 绘制眼睛轮廓
            cv2.polylines(frame, [left_eye_pts], True, (0, 255, 0), 1)
            cv2.polylines(frame, [right_eye_pts], True, (0, 255, 0), 1)
            # 保存当前瞳孔位置
            current_pupil_positions = (left_pupil, right_pupil)
        # 检测眼动
        if last_pupil_positions is not None:
            current_eye_movement = detect_eye_movement(current_pupil_positions, last_pupil_positions)
        # 更新状态
        if current_eye_movement:
            if not eye_movement_detected:
                # 首次检测到眼动,记录开始时间
                eye_movement_start_time = datetime.datetime.now()
            eye_movement_detected = True
            non_live_face_count = 0  # 重置非真人计数
        else:
            eye_movement_detected = False
        # 更新上一帧瞳孔位置
        last_pupil_positions = current_pupil_positions
        # 更新眼动状态显示
        if eye_movement_detected:
            if eye_movement_start_time:
                # 计算眼动持续时间
                elapsed_time = (datetime.datetime.now() - eye_movement_start_time).total_seconds()
                eye_status_label.setText(f"眼动状态:检测到眼动({elapsed_time:.1f}秒后拍照)")
            else:
                eye_status_label.setText("眼动状态:检测到眼动")
        else:
            # 有人脸但没有眼动
            if faces:
                non_live_face_count += 1
                if non_live_face_count >= non_live_face_threshold:
                    eye_status_label.setText("眼动状态:未检测到眼动")
                else:
                    eye_status_label.setText(f"眼动状态:等待确认({non_live_face_count}/{non_live_face_threshold})")
            else:
                eye_status_label.setText("眼动状态:未检测到人脸")
        # 自动拍照逻辑(只有检测到眼动且人脸在中央框内时才允许拍照)
        if auto_capture_enabled and eye_movement_detected and face_in_center:
            if eye_movement_start_time:
                # 计算持续时间
                elapsed_time = (datetime.datetime.now() - eye_movement_start_time).total_seconds()
                # 眼动持续0.1秒后开始计时(避免瞬间眼动触发拍照)
                if not is_timing and elapsed_time >= 0.1:
                    face_detected_time = datetime.datetime.now()
                    is_timing = True
                    timer_label.setText(f"自动拍照:眼动检测中 {face_continuous_time}秒后拍照")
                if is_timing:
                    current_time = datetime.datetime.now()
                    elapsed_time = (current_time - face_detected_time).total_seconds()
                    remaining_time = max(0, face_continuous_time - elapsed_time)
                    timer_label.setText(f"自动拍照:眼动检测中{remaining_time:.1f}秒后拍照")
                    if elapsed_time >= face_continuous_time:
                        capture_image()
                        is_timing = False
                        eye_movement_start_time = None
                        timer_label.setText("自动拍照:已启用")
            else:
                timer_label.setText("自动拍照:检测到眼动,准备计时")
        elif not face_in_center and len(faces) > 0:
            timer_label.setText("自动拍照:请将人脸移至中央框内")
        elif not eye_movement_detected and len(faces) > 0 and face_in_center:
            timer_label.setText("自动拍照:检测到人脸但无眼动")
        else:
            timer_label.setText("自动拍照:未检测到人脸")
        # 调整图像尺寸并显示
        display_size = (780, 500)
        frame = cv2.resize(frame, display_size)
        frame = draw_chinese_text(frame, "人脸检测与眼动识别系统", (10, 30), 20, (0, 255, 255))
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).rgbSwapped()
        video_label.setPixmap(QPixmap.fromImage(q_img))


# 手动拍照类,禁用自动
def manual_capture_image():
    global auto_capture_enabled, is_timing, cap
    # 检查是否有位于中央框内的人脸
    ret, frame = cap.read()
    if ret:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detector(rgb_frame)
        face_in_center = any(is_face_in_center(frame, face) for face in faces)
        '''if not face_in_center:
            QMessageBox.information(None, "提示", "请将人脸移至中央框内再拍照")
            return'''
    # 临时禁用自动拍照,防止与手动冲突
    auto_capture_enabled = False
    is_timing = False  # 重置计时
    manual_capture_button.setText("正在拍照...")
    manual_capture_button.setStyleSheet("background-color:#607D8B;color:white;")  # 背景
    # 拍照
    capture_image()
    # 拍照完成后重新启用自动拍照
    auto_capture_enabled = True
    manual_capture_button.setText("手动拍照")
    manual_capture_button.setStyleSheet("background-color:#4CAF50;color:white;")
    timer_label.setText("自动拍照: 已启用")


# 自动截取图像,有人脸才会截取
def capture_image():
    global cap, detector, actual_width, actual_height
    # 读取帧
    ret, frame = cap.read()
    if not ret:
        show_error("错误", "无法捕获图像")
        return
    # 检测人脸
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector(rgb_frame)
    # 检查是否有位于中央框内的人脸
    valid_faces = [face for face in faces if is_face_in_center(frame, face)]
    if len(valid_faces) == 0:
        QMessageBox.information(None, "提示", "未在中央框内检测到人脸,请调整姿势")
        return
    # 保存照片
    desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")
    photo_dir = os.path.join(desktop_path, "photo")
    os.makedirs(photo_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(photo_dir, f"face_{timestamp}.jpg")
    cv2.imwrite(file_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
    '''
    # 显示拍照方式和眼动状态
    capture_method = "手动拍照" if not auto_capture_enabled else "自动拍照"
    eye_status = "是" if eye_movement_detected else "否"
    QMessageBox.information(
        None,
        "成功",
        f"已保存照片到:{file_path}\n分辨率:{actual_width}x{actual_height}\n拍照方式:{capture_method}\n检测到眼动:{eye_status}"
    )
    '''
    recognize_face_from_captured_image(file_path)


# 对捕获的图像进行人脸识别
def recognize_face_from_captured_image(image_path):
    global known_face_encodings, known_face_names
    try:
        results = recognize_faces_in_image(image_path, known_face_encodings, known_face_names,
                                           output_dir=result_image_dir)
        if results:
            name, confidence = results[0]
            capture_method = "手动" if not auto_capture_enabled else "自动"
            eye_status = "是" if eye_movement_detected else "否"
            message = f"识别结果:\n学生姓名:{name}\n置信度:{confidence:.2f}\n拍照方式:{capture_method}\n检测到眼动:{eye_status}"
            QMessageBox.information(None, "人脸识别结果", message)
        else:
            capture_method = "手动" if not auto_capture_enabled else "自动"
            eye_status = "是" if eye_movement_detected else "否"
            QMessageBox.information(None, "人脸识别结果",
                                    f"未识别出已知人脸\n拍照方式:{capture_method}\n检测到眼动:{eye_status}")
    except Exception as e:
        print(f"人脸识别过程中出错: {str(e)}")
        QMessageBox.critical(None, "识别错误", f"人脸识别过程中出错: {str(e)}")


# 训练人脸模型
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
                message = f"训练进度:{progress:.2f}%,学生姓名{student_name},编码:{face_encodings[0]}"
            else:
                message = f"训练进度:{progress:.2f}%,学生姓名:{student_name},未检测到人脸"
            print(message, end="\r", flush=True)
    print("训练完成!")
    return known_face_encodings, known_face_names


# 保存编码
def save_face_encodings(encodings, names, file_path):
    data = {"encodings": encodings, "names": names}
    with open(file_path, "wb") as f:
        pickle.dump(data, f)


# 一个人脸一个编码
def load_face_encodings(file_path):
    try:
        with open(file_path, "rb") as f:
            data = pickle.load(f)
        return data["encodings"], data["names"]
    except FileNotFoundError:
        return None, None


# 人脸图片输出结果
def recognize_faces_in_image(image_path, known_face_encodings, known_face_names, output_dir=None):
    unknown_image = face_recognition.load_image_file(image_path)
    face_locations = face_recognition.face_locations(unknown_image)
    face_encodings = face_recognition.face_encodings(unknown_image, face_locations)
    pil_image = Image.fromarray(unknown_image)
    draw = ImageDraw.Draw(pil_image)
    font_path = FONT_PATH  # 可替换为系统中存在的字体
    font_size = 30
    font = ImageFont.truetype(font_path, font_size)
    results = []
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = face_distances.argmin()
        if matches[best_match_index]:
            name = known_face_names[best_match_index]
            confidence = 1 - face_distances[best_match_index]
        else:
            confidence = 0
        results.append((name, confidence))
        # 绘制人脸框和标签
        draw.rectangle(((left, top), (right, bottom)), outline=(0, 0, 255), width=5)
        text = f"{name}:{confidence:.2f}"
        # 文本尺寸计算
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        draw.rectangle(((right - text_width - 10, top), (right, top + text_height + 10)), fill=(0, 0, 255),
                       outline=(0, 0, 255))
        draw.text((right - text_width - 20, top + 20), text, fill=(255, 255, 255), font=font)
    del draw
    # 修改输出路径
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        output_path = os.path.join(output_dir, f"{name}_recognized{ext}")
    else:
        output_path = os.path.splitext(image_path)[0] + "_recognized.jpg"
    pil_image.save(output_path)
    # 对空结果的处理
    if results:
        print(f"识别结果已保存到{output_path},姓名:{results[0][0]},置信度:{results[0][1]}")
        # 保存结果到文件
        save_results_to_file(results, result_file)
    else:
        print(f"识别结果已保存到{output_path},未检测到人脸")
    return results


# 识别结果信息
def save_results_to_file(results, file_path):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    capture_method = "手动" if not auto_capture_enabled else "自动"
    eye_status = "是" if eye_movement_detected else "否"
    with open(file_path, 'a', encoding='utf-8') as f:
        for name, confidence in results:
            f.write(f"学生姓名:{name},比对时间:{now},置信度:{confidence:.2f}, "
                    f"拍照方式:{capture_method},眼动检测:{eye_status}\n")


# 错误提示框
def show_error(title, message):
    QMessageBox.critical(None, title, message)


# 清空缓存
def cleanup_resources():
    global cap, timer
    if cap and cap.isOpened():
        cap.release()
    if timer:
        timer.stop()


if __name__ == "__main__":
    # 检查中文字体文件是否存在,若不存在则使用系统默认字体
    if not os.path.exists(FONT_PATH):
        FONT_PATH = "C:/Windows/Fonts/simhei.ttf"  # 尝试使用系统黑体
    app = QApplication(sys.argv)
    window = QMainWindow()
    init_camera()
    create_gui(window)
    window.destroyed.connect(cleanup_resources)
    window.show()
    sys.exit(app.exec())

