import os
import cv2
import numpy as np

def create_dummy_dataset(base_path="data/kitti", seq="00", num_frames=50):
    print("Генерація синтетичного датасету KITTI...")

    # 1. Створюємо правильну структуру директорій
    seq_dir = os.path.join(base_path, "sequences", seq)
    img_dir = os.path.join(seq_dir, "image_0")
    pose_dir = os.path.join(base_path, "poses")

    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(pose_dir, exist_ok=True)

    # 2. Створюємо файл калібрування (calib.txt)
    # Це реальні параметри камери з датасету KITTI
    calib_path = os.path.join(seq_dir, "calib.txt")
    with open(calib_path, "w") as f:
        f.write("P0: 718.856 0.0 607.1928 0.0 0.0 718.856 185.2157 0.0 0.0 0.0 1.0 0.0\n")

    # 3. Створюємо Ground Truth координати (poses/00.txt)
    # Імітуємо рух прямо (вздовж осі Z) на 0.5 метра за кадр
    pose_path = os.path.join(pose_dir, f"{seq}.txt")
    with open(pose_path, "w") as f:
        for i in range(num_frames):
            z_movement = i * 0.5
            pose_line = f"1.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 1.0 {z_movement}\n"
            f.write(pose_line)

    # 4. Генеруємо кадри з ознаками для детектора OpenCV
    # Роздільна здатність KITTI
    width, height = 1226, 370
    np.random.seed(42)

    # Генеруємо 400 випадкових "3D-точок" у просторі перед камерою
    # x (вправо/вліво), y (вгору/вниз), z (глибина)
    points_3d = np.random.rand(400, 3) * [30, 15, 60] - [15, 7, -10]

    for i in range(num_frames):
        img = np.zeros((height, width), dtype=np.uint8)
        cam_z = i * 0.5  # Камера їде вперед

        for pt in points_3d:
            x, y, z = pt[0], pt[1], pt[2] - cam_z

            # Якщо точка все ще перед камерою (не проїхали її)
            if z > 1:
                # Проектуємо 3D-точку на 2D-площину камери (pinhole camera model)
                u = int(718.856 * x / z + 607.1928)
                v = int(718.856 * y / z + 185.2157)

                # Якщо точка потрапляє в кадр, малюємо її (створюємо кут/пляму для детектора)
                if 0 <= u < width and 0 <= v < height:
                    # Малюємо квадратик, щоб FAST-детектор точно його знайшов
                    cv2.rectangle(img, (u-2, v-2), (u+2, v+2), 255, -1)

        # Зберігаємо кадр у форматі 000000.png
        img_path = os.path.join(img_dir, f"{i:06d}.png")
        cv2.imwrite(img_path, img)

    print(f"Готово! Синтетичний датасет створено у папці: {base_path}")

if __name__ == "__main__":
    create_dummy_dataset()
