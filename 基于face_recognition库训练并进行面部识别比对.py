# 导入所需模块
import os
import face_recognition
from PIL import Image, ImageDraw, ImageFont
import pickle
import random
from datetime import datetime
import dlib

# 检查GPU是否可用
if dlib.DLIB_USE_CUDA:
    print("GPU is available and will be used for acceleration.")
else:
    print("GPU is not available. Using CPU for processing.")


# 定义加载已知人脸的函数
def load_known_faces(folder_path):
    known_face_encodings = []
    known_face_names = []
    student_folders = [os.path.join(folder_path, student) for student in os.listdir(
        folder_path) if os.path.isdir(os.path.join(folder_path, student))]
    total_students = len(student_folders)

    for i, student_folder in enumerate(student_folders, start=1):
        student_name = os.path.basename(student_folder)
        image_files = [os.path.join(student_folder, filename) for filename in os.listdir(
            student_folder) if filename.endswith(('.png', '.jpg', '.jpeg'))]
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
                message = f"训练进度: {progress:.2f}%，学生姓名：{student_name}，编码：{face_encodings[0]}"
            else:
                message = f"训练进度: {progress:.2f}%，学生姓名：{student_name}，未检测到人脸"
            print(message, end="\r", flush=True)

    print("训练完成！")
    return known_face_encodings, known_face_names


# 定义保存人脸编码的函数
def save_face_encodings(encodings, names, file_path):
    data = {"encodings": encodings, "names": names}
    with open(file_path, "wb") as f:
        pickle.dump(data, f)


# 定义加载人脸编码的函数
def load_face_encodings(file_path):
    try:
        with open(file_path, "rb") as f:
            data = pickle.load(f)
        return data["encodings"], data["names"]
    except FileNotFoundError:
        return None, None


# 定义人脸识别函数（修复了索引错误）
def recognize_faces_in_image(image_path, known_face_encodings, known_face_names, output_dir=None):
    unknown_image = face_recognition.load_image_file(image_path)
    face_locations = face_recognition.face_locations(unknown_image)
    face_encodings = face_recognition.face_encodings(unknown_image, face_locations)

    pil_image = Image.fromarray(unknown_image)
    draw = ImageDraw.Draw(pil_image)

    # 加载中文字体（确保路径正确）
    font_path = r'C:\Windows\Fonts\simhei.ttf'  # 可替换为系统中存在的字体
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
        text = f"{name}: {confidence:.2f}"

        # 更可靠的文本尺寸计算
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        draw.rectangle(((right - text_width - 10, top), (right, top + text_height + 10)),
                       fill=(0, 0, 255), outline=(0, 0, 255))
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

    # 修复：增加对空结果的处理
    if results:
        print(f"识别结果已保存到 {output_path}, 姓名： {results[0][0]}, 置信度： {results[0][1]}")
    else:
        print(f"识别结果已保存到 {output_path}, 未检测到人脸")

    return results


# 定义复制随机学生图片的函数
def copy_random_student_images(source_folder, test_folder, num_students=3):
    students = [student for student in os.listdir(
        source_folder) if os.path.isdir(os.path.join(source_folder, student))]
    random_students = random.sample(students, num_students)

    for student in random_students:
        student_folder = os.path.join(source_folder, student)
        image_files = [os.path.join(student_folder, filename) for filename in os.listdir(
            student_folder) if filename.endswith(('.png', '.jpg', '.jpeg'))]
        if image_files:
            random_image = random.choice(image_files)
            target_image_path = os.path.join(test_folder, os.path.basename(random_image))
            with open(random_image, 'rb') as src, open(target_image_path, 'wb') as dst:
                dst.write(src.read())


# 定义保存结果到文件的函数
def save_results_to_file(results, file_path):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(file_path, 'a', encoding='utf-8') as f:
        for name, confidence in results:
            f.write(f"学生姓名: {name}, 比对时间: {now}, 置信度: {confidence:.2f}\n")


# 主程序
if __name__ == "__main__":
    # 配置路径（请替换为实际路径）
    photo_folder = r'C:/Users/Admin/Desktop/facetest/照片'
    photo_folder_fix = r'C:/Users/Admin/Desktop/facetest/照片'
    test_folder = r'C:/Users/Admin/Desktop/photo'
    encodings_file = r'C:/Users/Admin/Desktop/facetest/face_encodings.pkl'
    encodings_file_fix = r'C:/Users/Admin/Desktop/facetest/face_encodings_fix.pkl'
    result_file = r'C:/Users/Admin/Desktop/facetest/recognition_results.txt'
    result_image_dir = r'C:\Users\Admin\Desktop\result'
    # 加载特征模型
    known_face_encodings, known_face_names = load_face_encodings(encodings_file_fix)

    if known_face_encodings is None or known_face_names is None:
        print("未找到特征模型，重新生成...")
        known_face_encodings, known_face_names = load_known_faces(photo_folder_fix)
        save_face_encodings(known_face_encodings, known_face_names, encodings_file_fix)
        print("特征模型已保存。")

    # 复制随机学生照片（可选）
    # copy_random_student_images(photo_folder_fix, test_folder)

    # 处理测试图片
    test_images = [filename for filename in os.listdir(
        test_folder) if filename.endswith(('.png', '.jpg', '.jpeg'))]
    total_test_images = len(test_images)

    for i, filename in enumerate(test_images, start=1):
        image_path = os.path.join(test_folder, filename)
        try:
            results = recognize_faces_in_image(image_path, known_face_encodings, known_face_names, output_dir=result_image_dir)
            # 确保results非空再保存
            if results:
                save_results_to_file(results, result_file)
        except Exception as e:
            print(f"处理图片 {filename} 时出错: {e}")
            continue

        progress = i / total_test_images * 100
        print(f"比对进度: {progress:.2f}% ", end="\r")

    print("\n所有图片处理完成！")