import cv2
import dlib
import numpy as np
from imutils import face_utils
from PIL import ImageFont, ImageDraw, Image  # 新增：用于中文显示

# --------------------------- 配置参数 ---------------------------
FONT_PATH = "simsun.ttc"  # 中文字体文件路径（需放在同目录，可从Windows系统获取）
EYE_THRESHOLD = 40  # 眼睛阈值处理参数
BLUR_KERNEL = (7, 7)  # 高斯模糊核大小

# --------------------------- 初始化资源 ---------------------------
# 初始化Dlib的人脸检测器和面部特征点预测器
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

'''
Dlib 的 68 点面部特征点模型将人脸划分为多个区域，每个区域对应一组连续的索引值。例如：
下颌线：0-16
眉毛：17-26（左眉 17-21，右眉 22-26）
鼻子：27-35
眼睛：36-47（左眼 36-41，右眼 42-47）
嘴巴：48-67
imutils 库对这些索引进行了预定义，通过字典 FACE_LANDMARKS_IDXS 映射区域名称到对应的起止索引
'''

# 眼睛特征点索引（来自imutils预定义）
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]


# --------------------------- 工具函数定义 ---------------------------
#图像预处理
def preprocess_eye(image):
    """
    预处理眼睛图像以增强瞳孔特征
    参数：
        image: 输入的眼睛区域彩色图像
    返回：
        threshold: 二值化后的瞳孔掩码图像
    """
    # 原图 → 高斯模糊（7×7） → 阈值处理：
    # 转换为灰度图
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 高斯模糊去噪
    '''
    src：输入图像（在你的代码中是 gray，即灰度图像）。
    ksize：高斯核的大小，必须是奇数。在你的代码中是 BLUR_KERNEL = (7, 7)，表示使用 7×7 的卷积核。核越大，图像模糊效果越明显。宽度和高度可以不同，但必须都是奇数。
    sigmaX：X 方向的高斯核标准差。设置为 0 时，函数会根据核大小自动计算标准差（计算公式为 sigma = 0.3*((ksize-1)*0.5 - 1) + 0.8）。
    sigmaY（可选）： 方向的高斯核标准差。若不指定，则默认与 sigmaX 相同。
    borderType（可选）：边界填充类型，默认值为 cv2.BORDER_DEFAULT。
    
    高斯模糊是一种线性平滑滤波，主要用于：减少图像噪声：通过邻域平均降低随机噪声的影响。平滑图像：弱化细节，突出整体特征。预处理步骤：在边缘检测、阈值处理等操作前使用，避免噪声导致的误判。
    为什么需要模糊？眼睛图像可能包含睫毛、反光等噪声，这些会干扰瞳孔的二值化处理。高斯模糊可以平滑这些细节，使瞳孔区域更连续、完整。
    '''
    blur = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)

    # 二值化处理（黑色为瞳孔区域）
    _, threshold = cv2.threshold(blur, EYE_THRESHOLD, 255, cv2.THRESH_BINARY_INV)

    '''
    cv2.threshold 是瞳孔检测的核心步骤，通过二值化将瞳孔从复杂背景中分离出来。合理调整阈值和选择二值化类型，可显著提升追踪稳定性。在实际应用中，建议结合实时图像调试阈值，并根据场景需求选择固定阈值或自适应阈值方法。
    src:输入图像（在代码中是经过高斯模糊的灰度图像 blur）。
    thresh：阈值（代码中用 EYE_THRESHOLD 表示，默认值为 40）。像素值大于或小于该阈值的像素会被归为不同类别（由 type 参数决定）。光照较强：瞳孔更暗，阈值可设低（如 30）。光照较弱：瞳孔与眼白对比度降低，阈值需设高（如 50）。
    maxval：当像素值满足条件时的赋值（此处设为 255，即白色）。
    type：二值化类型，此处使用 cv2.THRESH_BINARY_INV，表示反二进制阈值化。瞳孔是暗区域，需将其转为白色（高对比度），以便 findContours 检测最大轮廓（瞳孔）。
    低于阈值的像素（暗区域，如瞳孔）被设为 maxval（白色）。高于阈值的像素（亮区域，如眼白）被设为 0（黑色）。注意：与 cv2.THRESH_BINARY 相反，因此称为 INV（Inverse，反转）。
    在眼球追踪中的作用,从眼睛图像中提取瞳孔区域，使其成为高对比度的白色区域（便于后续轮廓检测）。
    '''
    return threshold

#瞳孔位置
def detect_pupil(eye_image, threshold):
    """
    检测瞳孔位置
    参数：
        eye_image: 原始眼睛区域彩色图像（用于绘制结果）
        threshold: 预处理后的二值化图像
    返回：
        pupil_center: 瞳孔中心坐标元组 (cx, cy)，未检测到时返回None
    """
    # 查找轮廓（只检测外轮廓）
    '''
    二值图像中查找轮廓，是眼球追踪中提取瞳孔的关键步骤。 是瞳孔检测的核心步骤，通过合理选择检索模式和近似方法，可高效提取瞳孔轮廓。实际应用中需结合图像预处理（阈值、模糊、形态学操作）和后处理（轮廓筛选），以应对复杂光照和噪声干扰。
    image：输入图像，必须是二值图像（如阈值处理后的threshold），非零像素被视为前景，零像素被视为背景。
    mode： 轮廓检索模式，此处使用cv2.RETR_EXTERNAL，表示只检测最外层轮廓。 适用场景：瞳孔是眼睛图像中最大的连续黑色区域，外层轮廓即为瞳孔边缘。
    method：轮廓近似方法，此处使用cv2.CHAIN_APPROX_SIMPLE，表示只保留水平、垂直和对角线的端点。效果：大幅压缩轮廓点数量，减少内存占用。例如，一个矩形轮廓只需 4 个点（四个角）表示。
    返回值解析
    contours：检测到的轮廓列表，每个轮廓是一个numpy数组，表示轮廓上的点集（形状为(N, 1, 2)，N 为点数）。
    hierarchy：轮廓的层次结构信息（此处用_忽略），用于描述轮廓之间的嵌套关系。由于使用RETR_EXTERNAL，只返回最外层轮廓，无需层次信息。
   
   为什么用RETR_EXTERNAL？瞳孔特性：瞳孔是眼睛中最大的连续区域，且无嵌套结构。避免干扰：若使用RETR_TREE（检测所有轮廓并建立层次），可能会误检睫毛、反光等小区域。
   为什么用CHAIN_APPROX_SIMPLE？减少计算量：瞳孔轮廓通常接近圆形，使用CHAIN_APPROX_SIMPLE可将连续点压缩为端点，大幅减少后续处理的点数量。节省内存：从数千个点压缩到数十个点，提升性能。
    
    '''
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None  # 未检测到轮廓

    # 按面积排序，取最大轮廓（假设为瞳孔）
    pupil_contour = max(contours, key=lambda cnt: cv2.contourArea(cnt))

    # 计算轮廓矩
    M = cv2.moments(pupil_contour)
    if M["m00"] == 0:
        return None  # 避免除零错误

    # 计算重心坐标
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    # 在眼睛图像上绘制瞳孔中心和轮廓（调试用）
    '''
    eye_image：目标图像（眼睛区域的彩色图像），修改将直接作用于原图。
    (cx, cy)： 圆心坐标，来自轮廓矩计算的重心 (cx, cy)。
    3：圆的半径（像素），此处设置为 3，表示一个小圆点。
    (0, 0, 255)：颜色（BGR 格式），(0, 0, 255) 对应红色（OpenCV 默认颜色空间为 BGR）。
    -1：线宽，负值（如 -1）表示填充整个圆形，形成实心圆。在瞳孔中心位置绘制一个醒目的红色圆点，便于直观验证检测结果。
    '''
    cv2.circle(eye_image, (cx, cy), 3, (0, 0, 255), -1)  # 红色圆心
    '''
    eye_image：目标图像（同上）。
    [pupil_contour]：轮廓列表，必须是包含多个轮廓的列表（即使只有一个轮廓，也需用 [] 包裹）。pupil_contour 是 findContours 返回的轮廓数组（形状为 (N, 1, 2)）。
    -1：要绘制的轮廓索引。-1 表示绘制所有轮廓。此处仅一个轮廓，因此用 -1 或 0 均可。
    (255, 0, 0)：颜色（BGR 格式），(255, 0, 0) 对应蓝色。
    1：线宽（像素），此处设置为 1，表示细线条。沿瞳孔边缘绘制蓝色轮廓线，直观展示检测到的瞳孔边界。
    '''
    cv2.drawContours(eye_image, [pupil_contour], -1, (255, 0, 0), 1)  # 蓝色轮廓

    return (cx, cy)

#判断方向
def get_gaze_direction(eye_width, eye_height, pupil_center):
    """
    根据瞳孔位置判断视线方向
    参数：
        eye_width: 眼睛区域宽度
        eye_height: 眼睛区域高度
        pupil_center: 瞳孔中心坐标元组 (cx, cy)
    返回：
        direction: 视线方向字符串（如"上-左"）
    """
    if pupil_center is None:
        return "未知"

    cx, cy = pupil_center
    # 计算归一化坐标（0-1之间）
    norm_x = cx / eye_width
    norm_y = cy / eye_height

    # 水平方向判断（左/中/右）
    horizontal = "中"
    if norm_x < 0.35:
        horizontal = "左"
    elif norm_x > 0.65:
        horizontal = "右"

    # 垂直方向判断（上/中/下）
    vertical = "中"
    if norm_y < 0.35:
        vertical = "上"
    elif norm_y > 0.65:
        vertical = "下"

    return f"{vertical}→{horizontal}"  # 优化显示格式

#绘制文本
def draw_chinese_text(img, text, position, font_size=12, color=(0, 255, 0)):
    """
    在图像上绘制中文字符（解决OpenCV原生不支持中文的问题）
    参数：
        img: 输入图像（BGR格式）
        text: 待绘制的中文文本
        position: 文本左下角坐标 (x, y)
        font_size: 字体大小
        color: 文本颜色（BGR格式）
    """
    # 将OpenCV图像转换为PIL格式
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(FONT_PATH, font_size)

    # 绘制文本
    draw.text(position, text, font=font, fill=color)

    # 转换回OpenCV格式
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# --------------------------- 主程序逻辑 ---------------------------
# 打开摄像头（0表示默认摄像头，可改为视频文件路径）
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break  # 读取失败时退出

    # 图像预处理
    frame = cv2.flip(frame, 1)  # 镜像翻转（方便观察）
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 人脸检测
    faces = detector(gray, 0)  # 0表示不进行金字塔缩放

    for face in faces:
        # 获取面部特征点（68点坐标）
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)  # 转换为numpy数组

        # ---------------- 提取左眼区域 ----------------
        left_eye_pts = shape[lStart:lEnd]
        # 计算眼睛外接矩形
        x1, y1, w1, h1 = cv2.boundingRect(left_eye_pts)
        # 提取原始图像中的眼睛区域
        left_eye_img = frame[y1:y1 + h1, x1:x1 + w1].copy()

        # ---------------- 提取右眼区域 ----------------
        right_eye_pts = shape[rStart:rEnd]
        x2, y2, w2, h2 = cv2.boundingRect(right_eye_pts)
        right_eye_img = frame[y2:y2 + h2, x2:x2 + w2].copy()

        # ---------------- 处理左眼 ----------------
        if left_eye_img.size > 0:
            left_thresh = preprocess_eye(left_eye_img) #原图 → 高斯模糊（7×7） → 阈值处理：
            left_pupil = detect_pupil(left_eye_img, left_thresh) # 瞳孔检测：

            if left_pupil:
                # 转换为全局坐标
                gx, gy = x1 + left_pupil[0], y1 + left_pupil[1]
                cv2.circle(frame, (gx, gy), 3, (0, 0, 255), -1)  # 绘制瞳孔

                # 计算视线方向
                left_dir = get_gaze_direction(w1, h1, left_pupil)
                # 绘制中文文本（调用自定义函数）
                frame = draw_chinese_text(frame, f"左：{left_dir}", (x1, y1 - 20), 14)

        # ---------------- 处理右眼 ----------------
        if right_eye_img.size > 0:
            right_thresh = preprocess_eye(right_eye_img)
            right_pupil = detect_pupil(right_eye_img, right_thresh)

            if right_pupil:
                gx, gy = x2 + right_pupil[0], y2 + right_pupil[1]
                cv2.circle(frame, (gx, gy), 3, (0, 0, 255), -1)

                right_dir = get_gaze_direction(w2, h2, right_pupil)
                frame = draw_chinese_text(frame, f"右：{right_dir}", (x2, y2 - 20), 14)

        # 绘制眼睛轮廓（绿色线条）
        cv2.polylines(frame, [left_eye_pts], True, (0, 255, 0), 1)
        cv2.polylines(frame, [right_eye_pts], True, (0, 255, 0), 1)

    # ---------------- 界面显示 ----------------
    # 添加标题
    frame = draw_chinese_text(frame, "眼球追踪系统", (10, 30), 20, (0, 255, 255))
    # 显示帧率（可选功能，需自行添加计时逻辑）
    cv2.imshow("Eye Tracking", frame)

    # 退出逻辑（按ESC键或'q'键）
    key = cv2.waitKey(1)
    if key in [27, ord('q')]:
        break

# --------------------------- 资源释放 ---------------------------
cap.release()
cv2.destroyAllWindows()

'''
1. 创建并激活新环境（推荐）
为避免依赖冲突，建议在独立环境中安装 dlib：

conda create -n dlib-env python=3.9
conda activate dlib-env

2. 通过 conda-forge 安装 dlib
使用以下命令直接从 conda-forge 安装预编译的 dlib 包：
bash
conda install -c conda-forge dlib


使用 Dlib 检测面部 68 个特征点，精确定位眼睛区域
通过图像处理技术增强瞳孔特征并检测瞳孔位置
分析瞳孔在眼睛中的相对位置，判断视线方向（上 / 中 / 下 / 左 / 右）
在视频画面上实时标注眼睛轮廓、瞳孔位置和视线方向
这个实现结合了 Dlib 的高精度面部特征点检测能力和传统图像处理方法，能够在不同光照条件下实现较为稳定的眼球追踪。

中文显示解决方案：
使用PIL库的ImageFont加载中文字体（需准备字体文件，如 Windows 的simsun.ttc）
定义draw_chinese_text函数，将 OpenCV 图像转换为 PIL 格式后绘制中文
字体文件获取方式：从 Windows 系统目录C:\Windows\Fonts中复制simsun.ttc到程序目录
参数可配置化：
将阈值、模糊核等参数提取到顶部，方便调试
视线方向判断的阈值从0.4/0.6调整为0.35/0.65，增加判断区间的鲁棒性
代码结构优化：
按功能模块化组织代码（初始化、工具函数、主逻辑）
增加详细的类型注释和参数说明
提取重复代码（如左右眼处理逻辑）
调试辅助功能：
在detect_pupil中绘制瞳孔轮廓（蓝色线条），方便调参
保留眼睛区域的实时处理结果（可注释掉绘制轮廓的代码减少干扰）
图像预处理增强：
添加镜像翻转（cv2.flip），使画面更符合直观感受
保持与原代码一致的高斯模糊和阈值处理流程
使用说明：
准备字体文件：
从 Windows 系统复制simsun.ttc到程序同目录
若为 Linux/macOS 系统，可使用noto-sans-cjk等开源中文字体
运行效果：
界面左上角显示 "眼球追踪系统" 标题
左右眼上方分别显示视线方向（如 "左：上→左"）
瞳孔位置用红色圆点标注，眼睛轮廓用绿色线条绘制
参数调整：
若瞳孔检测失败，可调整EYE_THRESHOLD值（推荐范围 30-50）
模糊核大小BLUR_KERNEL可调整去噪强度（需为奇数）

'''