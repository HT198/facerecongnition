# 导入 os 模块，用于处理文件和目录路径、文件系统操作等
import os
# 导入 face_recognition 库，用于人脸识别相关操作，如人脸编码、人脸比对等
import face_recognition
# 从 PIL（Python Imaging Library）库中导入 Image、ImageDraw 和 ImageFont 模块
# Image 用于处理图像文件，ImageDraw 用于在图像上绘制图形和文本，ImageFont 用于处理字体
from PIL import Image, ImageDraw, ImageFont
# 导入 pickle 模块，用于将 Python 对象序列化为二进制数据并保存到文件，或从文件中反序列化对象
import pickle
# 导入 random 模块，用于生成随机数，这里用于随机选择学生照片
import random
# 从 datetime 模块中导入 datetime 类，用于获取当前日期和时间，记录比对时间
from datetime import datetime
import dlib

#使用 conda install dlib face_recognition 安装dlib和face_recognition库
#利用face_recognition库，用于人脸识别相关操作，首先从照片文件夹中获取学生的姓名和面部照片，并使用face_recognition库进行人脸编码，并保存到文件中。
#再读取测试文件夹中的照片，利用face_recognition库的known_faces函数，并返回已知人脸的编码和对应的姓名。

# 检查GPU是否可用
if dlib.DLIB_USE_CUDA:
    print("GPU is available and will be used for acceleration.")
else:
    print("GPU is not available. Using CPU for processing.")


# 定义一个函数 load_known_faces，用于训练和加载已知人脸的编码和对应的姓名
# 参数 folder_path 是存储学生照片的文件夹路径
def load_known_faces(folder_path):
    # 用于存储已知人脸的编码
    known_face_encodings = []
    # 用于存储已知人脸对应的姓名
    known_face_names = []
    # 遍历指定文件夹下的所有子文件夹，筛选出是目录的子文件夹，并将其完整路径存储在 student_folders 列表中
    student_folders = [os.path.join(folder_path, student) for student in os.listdir(
        folder_path) if os.path.isdir(os.path.join(folder_path, student))]
    # 计算学生文件夹的总数
    total_students = len(student_folders)

    # 遍历每个学生文件夹
    for i, student_folder in enumerate(student_folders, start=1):
        # 获取当前学生文件夹的名称，即学生姓名
        student_name = os.path.basename(student_folder)
        # 遍历当前学生文件夹下的所有文件，筛选出以 .png、.jpg 或 .jpeg 结尾的文件，并将其完整路径存储在 image_files 列表中
        image_files = [os.path.join(student_folder, filename) for filename in os.listdir(
            student_folder) if filename.endswith(('.png', '.jpg', '.jpeg'))]
        # 计算当前学生文件夹下的图片文件总数
        total_images = len(image_files)

        # 遍历当前学生文件夹下的每张图片
        for j, image_path in enumerate(image_files, start=1):
            # 使用 face_recognition 库加载图片
            image = face_recognition.load_image_file(image_path)
            # 对图片中的人脸进行编码，得到人脸编码列表（每张照片中确保只有学生本人，只能产生一个编码）
            face_encodings = face_recognition.face_encodings(image)
            # 检查图片中是否检测到人脸
            if face_encodings:
                # 如果检测到人脸，取第一个人脸的编码
                face_encoding = face_encodings[0]
                # 将人脸编码添加到已知人脸编码列表中
                known_face_encodings.append(face_encoding)
                # 将对应的学生姓名添加到已知人脸姓名列表中
                known_face_names.append(student_name)

            # 计算编码进度，公式为 (当前学生序号 - 1 + 当前图片序号 / 当前学生图片总数) / 学生总数 * 100
            progress = (i - 1 + j / total_images) / total_students * 100
            # 打印编码进度，使用 end="\r" 使进度信息在同一行更新
            # 检查 face_encodings 是否为空
            if face_encodings:
                message = f"训练进度: {progress:.2f}%，学生姓名：{student_name}，编码：{face_encodings[0]}"
            else:
                message = f"训练进度: {progress:.2f}%，学生姓名：{student_name}，未检测到人脸"
            print(message, end="\r", flush=True)

    # 打印换行符，使后续输出不在进度信息行显示
    print("训练完成！")
    # 返回已知人脸编码和对应的姓名列表
    return known_face_encodings, known_face_names

# 定义一个函数 save_face_encodings，用于将已知人脸的编码和姓名保存到文件中
# 参数 encodings 是已知人脸的编码列表，names 是对应的姓名列表，file_path 是保存文件的路径
def save_face_encodings(encodings, names, file_path):
    # 创建一个字典，将编码和姓名存储在其中
    data = {
        "encodings": encodings,
        "names": names
    }
    # 以二进制写入模式打开文件
    with open(file_path, "wb") as f:
        # 使用 pickle 模块将字典数据序列化并保存到文件中
        pickle.dump(data, f)

# 定义一个函数 load_face_encodings，用于从文件中加载已知人脸的编码和姓名
# 参数 file_path 是存储编码和姓名的文件路径
def load_face_encodings(file_path):
    try:
        # 以二进制读取模式打开文件
        with open(file_path, "rb") as f:
            # 使用 pickle 模块从文件中反序列化数据
            data = pickle.load(f)
        # 返回反序列化后的编码和姓名列表
        return data["encodings"], data["names"]
    except FileNotFoundError:
        # 如果文件不存在，返回 None, None
        return None, None

# 定义一个函数 recognize_faces_in_image，用于在一张图片中识别已知人脸
# 参数 image_path 是待识别图片的路径，known_face_encodings 是已知人脸的编码列表，known_face_names 是对应的姓名列表
def recognize_faces_in_image(image_path, known_face_encodings, known_face_names):
    # 加载待识别的图片
    unknown_image = face_recognition.load_image_file(image_path)
    # 检测图片中人脸的位置，得到人脸位置列表
    face_locations = face_recognition.face_locations(unknown_image)
    # 对检测到的人脸进行编码，得到人脸编码列表
    face_encodings = face_recognition.face_encodings(unknown_image, face_locations)

    # 将图片转换为 PIL 图像对象，方便进行绘图操作
    pil_image = Image.fromarray(unknown_image)
    # 创建一个绘图对象，用于在图片上绘制矩形和文本
    draw = ImageDraw.Draw(pil_image)

    # 加载支持中文的字体，这里以 SimHei 为例，你可以根据实际情况替换
    font_path =  r'C:\Windows\Fonts\simfang.ttf'  # 字体文件路径，需确保该文件存在
    font_size = 30  # 字体大小
    font = ImageFont.truetype(font_path, font_size)

    # 用于存储识别结果的列表，每个元素是一个元组 (姓名, 置信度)
    results = []

    # 遍历检测到的人脸位置和对应的编码
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # 比较当前人脸编码与已知人脸编码，得到匹配结果列表
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        # 初始化姓名为未知
        name = "Unknown"
        # 计算当前人脸编码与已知人脸编码的距离，得到距离列表
        face_distances = face_recognition.face_distance(
            known_face_encodings, face_encoding)
        # 找到距离最小的索引
        best_match_index = face_distances.argmin()
        # 检查是否匹配成功
        if matches[best_match_index]:
            # 如果匹配成功，获取对应的姓名
            name = known_face_names[best_match_index]
            # 计算置信度，距离越小，置信度越高
            confidence = 1 - face_distances[best_match_index]
        else:
            # 如果匹配失败，置信度为 0
            confidence = 0

        # 将识别结果添加到结果列表中
        results.append((name, confidence))

        # 在图片上绘制人脸框，使用蓝色边框，宽度为 5 像素
        draw.rectangle(((left, top), (right, bottom)),
                       outline=(0, 0, 255), width=5)

        # 构建要显示的文本，包含姓名和置信度
        text = f"{name}: {confidence:.2f}"
        # 获取文本的宽度和高度
        #text_width, text_height = draw.textsize(text, font=font)
        # 使用 textbbox 方法获取文本边界框
        text_bbox = draw.textbbox((0, 0), text, font=font)
        # 计算文本的宽度和高度
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        # 在人脸框右上方绘制一个矩形，用于显示文本，填充颜色和边框颜色均为蓝色
        draw.rectangle(((right - text_width - 10, top), (right, top + text_height + 10)),
                       fill=(0, 0, 255), outline=(0, 0, 255))
        # 在矩形内绘制文本，文本颜色为白色
        draw.text((right - text_width - 20, top + 20),
                  text, fill=(255, 255, 255), font=font)

    # 删除绘图对象，释放资源
    del draw

    # 构建保存识别结果图片的路径，在原图片文件名后添加 _recognized.jpg
    output_path = os.path.splitext(image_path)[0] + "_recognized.jpg"
    # 保存识别后的图片
    pil_image.save(output_path)
    # 打印保存路径
    print(f"识别结果已保存到 {output_path}, 姓名： {results[0][0]}, 置信度： {results[0][1]}")

    # 返回识别结果列表
    return results

# 定义一个函数 copy_random_student_images，用于从源文件夹中随机选择指定数量的学生照片复制到测试文件夹
# 参数 source_folder 是源文件夹路径，test_folder 是测试文件夹路径，num_students 是要选择的学生数量，默认值为 3
def copy_random_student_images(source_folder, test_folder, num_students=3):
    # 遍历源文件夹下的所有子文件夹，筛选出是目录的子文件夹，并将其名称存储在 students 列表中
    students = [student for student in os.listdir(
        source_folder) if os.path.isdir(os.path.join(source_folder, student))]
    # 从 students 列表中随机选择 num_students 个学生
    random_students = random.sample(students, num_students)

    # 遍历随机选择的学生
    for student in random_students:
        # 构建当前学生文件夹的完整路径
        student_folder = os.path.join(source_folder, student)
        # 遍历当前学生文件夹下的所有文件，筛选出以 .png、.jpg 或 .jpeg 结尾的文件，并将其完整路径存储在 image_files 列表中
        image_files = [os.path.join(student_folder, filename) for filename in os.listdir(
            student_folder) if filename.endswith(('.png', '.jpg', '.jpeg'))]
        # 检查该学生文件夹下是否有图片文件
        if image_files:
            # 随机选择一张图片
            random_image = random.choice(image_files)
            # 构建目标图片文件的完整路径
            target_image_path = os.path.join(test_folder, os.path.basename(random_image))
            # 以二进制读取模式打开源图片文件
            with open(random_image, 'rb') as src, open(target_image_path, 'wb') as dst:
                # 将源图片文件的内容复制到目标图片文件
                dst.write(src.read())

# 定义一个函数 save_results_to_file，用于将识别结果保存到文件中
# 参数 results 是识别结果列表，file_path 是保存文件的路径
def save_results_to_file(results, file_path):
    # 获取当前日期和时间，并格式化为指定格式
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # 以追加模式打开文件，使用 UTF-8 编码
    with open(file_path, 'a', encoding='utf-8') as f:
        # 遍历识别结果列表
        for name, confidence in results:
            # 将识别结果（学生姓名、比对时间、置信度）写入文件
            f.write(
                f"学生姓名: {name}, 比对时间: {now}, 置信度: {confidence:.2f}\n")

# 当脚本作为主程序运行时执行以下代码
if __name__ == "__main__":
    # 照片文件夹路径，需要替换为实际路径
    photo_folder = r'D:\照片'
    photo_folder_fix = r'D:\修正照片'
    # 测试文件夹路径，需要替换为实际路径
    test_folder = r'D:\测试'
    # 特征模型保存路径
    encodings_file = r'D:\照片\face_encodings.pkl'
    encodings_file_fix = r'D:\修正照片\face_encodings_fix.pkl'
    # 结果文件保存路径
    result_file = r'D:\照片\recognition_results.txt'

    # 尝试加载特征模型
    known_face_encodings, known_face_names = load_face_encodings(encodings_file_fix)

    # 检查特征模型文件是否存在
    if known_face_encodings is None or known_face_names is None:
        # 如果特征模型文件不存在
        print("未找到特征模型，重新生成...")
        # 加载已知人脸编码和对应的姓名
        known_face_encodings, known_face_names = load_known_faces(photo_folder_fix)
        # 保存特征模型
        save_face_encodings(known_face_encodings,
                            known_face_names, encodings_file_fix)
        print("特征模型已保存。")

    # 复制随机学生照片到测试文件夹
    #copy_random_student_images(photo_folder_fix, test_folder)

    # 遍历测试文件夹中的所有文件，筛选出以 .png、.jpg 或 .jpeg 结尾的文件，并将其文件名存储在 test_images 列表中
    test_images = [filename for filename in os.listdir(
        test_folder) if filename.endswith(('.png', '.jpg', '.jpeg'))]
    # 计算测试图片的总数
    total_test_images = len(test_images)

    # 遍历测试图片
    for i, filename in enumerate(test_images, start=1):
        # 构建测试图片的完整路径
        image_path = os.path.join(test_folder, filename)
        # 对测试图片进行人脸识别，得到识别结果列表
        results = recognize_faces_in_image(
            image_path, known_face_encodings, known_face_names)
        # 将识别结果保存到文件中
        save_results_to_file(results, result_file)

        # 计算比对进度，公式为 当前图片序号 / 测试图片总数 * 100
        progress = i / total_test_images * 100
        # 打印比对进度，使用 end="\r" 使进度信息在同一行更新
        print(f"比对进度: {progress:.2f}% ", end="\r")

    # 打印换行符，使后续输出不在进度信息行显示
    print()



