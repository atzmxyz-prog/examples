# assignment report

Sinh viên: Nguyễn Trần Phi Anh - 3124580004

---

## 1. Giới thiệu file ban đầu

Đây là bộ **13 notebook Jupyter** minh họa các bước cơ bản của học sâu, được viết bằng Python với **Keras/TensorFlow**, NumPy, scikit-learn và Matplotlib.

### 1.1. Thư viện và dataset

| Thành phần      | Nội dung                                                                                                            |
| ----------------- | -------------------------------------------------------------------------------------------------------------------- |
| Ngôn ngữ        | Python 3                                                                                                             |
| Thư viện chính | TensorFlow / Keras, NumPy, scikit-learn, Matplotlib, Seaborn                                                         |
| Môi trường     | Jupyter Notebook, Google Colab                                                                                       |
| Dữ liệu         | MNIST, Iris, ảnh khuôn mặt (giới tính), FER2013 (cảm xúc), ảnh bàn tay (SegNet), ảnh xe (object detection) |
| Dữ liệu lớn    | Các file `.npy`, `.csv`, `.zip` không đưa vào Git; tải theo link trong notebook                          |

Do dự án đã cũ nên một số phần đã được cập nhật để có thể chạy với phiên bản mới . Các thay đổi cụ thể như sau.

1. **`keras.utils.vis_utils` -> `tensorflow.keras.utils`**

   Cũ:

   ```python
   from keras.utils.vis_utils import model_to_dot
   ```

   Mới:

   ```python
   from tensorflow.keras.utils import model_to_dot
   ```

   Áp dụng: `3. CNN + LSTM/MNIST_CNN_LSTM.ipynb`, `4. Training Utilities/2_Human_Gender_CNN.ipynb`, `4. Training Utilities/3_Emotion_Reg_CNN.ipynb`.
2. **`Adam(lr=...)` -> `Adam(learning_rate=...)`**

   Cũ:

   ```python
   model.compile(loss=loss, optimizer=Adam(lr=lr), metrics=['accuracy'])
   ```

   Mới:

   ```python
   model.compile(loss=loss, optimizer=Adam(learning_rate=lr), metrics=['accuracy'])
   ```
3. **Checkpoint `.hdf5` -> `.keras` và bỏ  `val_acc`**

   Cũ:

   ```python
   check_pointer = ModelCheckpoint(
       monitor='val_loss', save_best_only=True,
       filepath='{epoch:06d}-{loss:.4f}-{acc:.4f}-{val_loss:.4f}-{val_acc:.4f}.hdf5')

   model.load_weights('000027-0.2789-0.8976-0.3237-0.8773.hdf5')
   ```

   Mới:

   ```python
   check_pointer = ModelCheckpoint(
       monitor='val_loss', save_best_only=True,
       filepath='best.keras')

   model.load_weights('best.keras')
   ```

   Áp dụng: `4. Training Utilities/2_Human_Gender_CNN.ipynb`. Keras 3 chỉ nhận file `.keras` và không còn `val_acc` (đã đổi thành `val_accuracy`).
4. **`fit_generator` -> `model.fit` với `tf.data.Dataset`**

   Cũ:

   ```python
   history = model.fit_generator(
       datagen.flow(x_training, y_training, batch_size=batch_size),
       steps_per_epoch=len(x_training) / batch_size,
       validation_data=(x_testing, y_testing),
       epochs=epochs,
       callbacks=[early_stopping])
   ```

   Mới:

   ```python
   train_ds = tf.data.Dataset.from_tensor_slices((x_training, y_training))
   train_ds = train_ds.shuffle(1000).batch(batch_size)
   train_ds = train_ds.map(augment)

   history = model.fit(
       train_ds,
       validation_data=(x_testing, y_testing),
       epochs=epochs,
       callbacks=[early_stopping])
   ```

   Áp dụng: `4. Training Utilities/3_Emotion_Reg_CNN.ipynb`. Keras 3 đã bỏ `fit_generator` và `steps_per_epoch`.
5. **`ImageDataGenerator` -> các lớp augmentation của Keras**

   Cũ:

   ```python
   from keras.preprocessing.image import ImageDataGenerator

   datagen = ImageDataGenerator(
       rotation_range=45,
       width_shift_range=0.2,
       height_shift_range=0.2,
       horizontal_flip=True)
   ```

   Mới:

   ```python
   import tensorflow as tf

   data_augmentation = keras.Sequential([
       keras.layers.RandomRotation(0.125),          # 0.125 * 360 = 45 độ
       keras.layers.RandomTranslation(0.2, 0.2),
       keras.layers.RandomFlip('horizontal')])

   def augment(x, y):
       return data_augmentation(x, training=True), y
   ```

   Áp dụng: `4. Training Utilities/3_Emotion_Reg_CNN.ipynb`. `ImageDataGenerator` không còn trong Keras 3; augmentation được áp dụng trực tiếp trong pipeline `tf.data`.
6. **`np.float` -> `float`**

   Cũ:

   ```python
   rgb_out = np.ones((img_h, img_w, 3), dtype=np.float)
   ```

   Mới:

   ```python
   rgb_out = np.ones((img_h, img_w, 3), dtype=float)
   ```

   Áp dụng: `5. Others/1_segnet.ipynb`. NumPy 2 đã bỏ alias `np.float`.
7. **Bỏ import `keras.utils.np_utils`**

   Cũ:

   ```python
   from keras.utils import np_utils
   ```

   Mới: xóa dòng import . Nếu cần one-hot thì dùng `keras.utils.to_categorical`.

   Áp dụng: `5. Others/2_obj_detection.ipynb`.
8. **File trọng số `.h5` -> `.weights.h5`**

   Cũ:

   ```python
   model.save_weights("localize.h5")
   heatmodel = get_conv(input_shape=(None, None, 3), filename="localize.h5")
   ```

   Mới:

   ```python
   model.save_weights("localize.weights.h5")
   heatmodel = get_conv(input_shape=(None, None, 3), filename="localize.weights.h5")
   ```

   Áp dụng: `5. Others/2_obj_detection.ipynb`. Keras 3 bắt buộc đuôi `.weights.h5` khi lưu/đọc riêng trọng số.
9. **`device_lib` -> `tf.config.list_physical_devices`**

   Cũ:

   ```python
   from tensorflow.python.client import device_lib
   print(device_lib.list_local_devices())
   ```

   Mới:

   ```python
   gpus = tf.config.list_physical_devices('GPU')
   print(gpus if gpus else 'No GPU detected, running on CPU')
   ```

   Áp dụng: `0. Getting Started/getting_started.ipynb`. Đồng thời sửa dòng markdown "One GPU has been detected!" thành thông báo đúng với kết quả kiểm tra.
10. **Sửa trục kênh `axis=4` -> `axis=3`**

    Cũ:

    ```python
    x_training = np.expand_dims(x_training, axis=4)
    ```

    Mới:

    ```python
    x_training = np.expand_dims(x_training, axis=3)
    ```

    Áp dụng: `4. Training Utilities/3_Emotion_Reg_CNN.ipynb` (cả `x_training` và `x_testing`), và hai dòng chú thích tương ứng trong `2. CNN + MLP/3_Emotion_Reg_CNN.ipynb`. Đây là lỗi thật: mảng 3 chiều `(N, 48, 48)` không có trục 4 nên `axis=4` gây `AxisError`.

### 1.2. Cấu trúc folder

```text
examples/
├── 0. Getting Started/        # kiểm tra môi trường, Iris + Naive Bayes
├── 1. MLP/                    # MLP cho MNIST, xấp xỉ hàm Gaussian
├── 2. CNN + MLP/              # CNN cho MNIST, giới tính, cảm xúc
├── 3. CNN + LSTM/             # cộng 8 ảnh MNIST bằng CNN + LSTM
├── 4. Training Utilities/     # callback, checkpoint, augmentation
├── 5. Others/                 # SegNet, phát hiện vật thể
├── colab_getting_started.ipynb
```

### 1.3. Bảng tổng quát

| STT | folder | Notebook                                | Bài toán               | Đầu vào     | Đầu ra    | Hàm mất mát           | Ô code |
| --: | ------ | --------------------------------------- | ------------------------ | -------------- | ----------- | ------------------------ | ------: |
|   1 | 0      | `getting_started.ipynb`               | Kiểm tra TensorFlow/GPU | –             | –          | –                       |       4 |
|   2 | 0      | `Iris_Bayesian_decision_making.ipynb` | Phân loại Iris         | 4 đặc trưng | 3 lớp      | – (sklearn)             |       6 |
|   3 | 1      | `MNIST_MLP.ipynb`                     | Phân loại chữ số     | 28×28         | 10 lớp     | categorical crossentropy |      27 |
|   4 | 1      | `Func_apxm_MLP.ipynb`                 | Xấp xỉ PDF Gaussian 2D | (x1, x2)       | 1 giá trị | mean squared error       |       8 |
|   5 | 2      | `1_MNIST_CNN.ipynb`                   | Phân loại chữ số     | 28×28×1      | 10 lớp     | categorical crossentropy |      31 |
|   6 | 2      | `2_Human_Gender_CNN.ipynb`            | Phân loại giới tính  | 64×64×1      | 2 lớp      | categorical crossentropy |      12 |
|   7 | 2      | `3_Emotion_Reg_CNN.ipynb`             | Phân loại cảm xúc    | 48×48×1      | 7 lớp      | categorical crossentropy |      12 |
|   8 | 3      | `MNIST_CNN_LSTM.ipynb`                | Tính tổng 8 ảnh       | 8×28×28×1   | 1 số       | mean absolute error      |       9 |
|   9 | 4      | `2_Human_Gender_CNN.ipynb`            | Giới tính + callback   | 64×64×1      | 2 lớp      | categorical crossentropy |      14 |
|  10 | 4      | `3_Emotion_Reg_CNN.ipynb`             | Cảm xúc + augmentation | 48×48×1      | 7 lớp      | categorical crossentropy |      13 |
|  11 | 5      | `1_segnet.ipynb`                      | Phân đoạn bàn tay    | 96×96×1      | 96×96×7   | categorical crossentropy |      12 |
|  12 | 5      | `2_obj_detection.ipynb`               | Phát hiện ô tô       | 64×64×3      | heatmap     | mean squared error       |       9 |
|  13 | gốc   | `colab_getting_started.ipynb`         | Hướng dẫn Colab/Drive | –             | –          | –                       |       9 |

Tổng cộng: **13 notebook và 166 ô code**

## 2. baseline code của notebook

Mỗi notebook đều đi theo **cùng một khung 6 khối**. Và ứng với mỗi bài toán khác nhau thì phần thân của mỗi khối thay đổi tương ứng.

### 2.1. Khung 6 khối

```python
# ============================================================
# KHỐI 1. IMPORT
# ============================================================
import numpy as np
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from tensorflow.keras.optimizers import Adam

# ============================================================
# KHỐI 2. DỮ LIỆU
# ============================================================
# Nguồn: keras.datasets, np.load, np.loadtxt hoặc ảnh trên đĩa.
# Việc cần làm: chia train/test, đổi kiểu float32, chuẩn hóa, one-hot label.
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
y_train = keras.utils.to_categorical(y_train, num_classes)
y_test = keras.utils.to_categorical(y_test, num_classes)

# ============================================================
# KHỐI 3. KHAI BÁO MÔ HÌNH
# ============================================================
input_image = Input(shape=input_shape, name='Input')
x = input_image
# ... Dense / Conv2D / MaxPooling2D / LSTM / Dropout ...
output_label = Dense(num_classes, activation='softmax', name='output')(x)

model = Model(inputs=input_image, outputs=output_label, name='my_model')
model.summary()

# ============================================================
# KHỐI 4. COMPILE
# ============================================================
model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=1e-4),
    metrics=['accuracy'])

# ============================================================
# KHỐI 5. HUẤN LUYỆN
# ============================================================
history = model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    batch_size=128,
    epochs=30)

# ============================================================
# KHỐI 6. ĐÁNH GIÁ VÀ DỰ ĐOÁN
# ============================================================
score = model.evaluate(x_test, y_test)
print('Test loss:', score[0])
print('Test accuracy:', score[1])

y_pred = model.predict(x_test)
```

### 2.2. Các biến thể

| Trường hợp               | Khác ở khối nào                                                                 | Ví dụ                                                    |
| --------------------------- | ----------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| Regression                  | Khối 3 bỏ `softmax`, khối 4 dùng `mse`/`mae`, khối 6 không có accuracy | `Func_apxm_MLP`, `MNIST_CNN_LSTM`, `2_obj_detection` |
| Ảnh nhiều chiều          | Khối 2 thêm chiều kênh `(H, W, 1)` hoặc `(H, W, 3)`                        | `2_Human_Gender_CNN`, `3_Emotion_Reg_CNN`              |
| Dữ liệu dạng chuỗi ảnh | Khối 3 dùng `TimeDistributed` + `LSTM`                                        | `MNIST_CNN_LSTM`                                         |
| Có callback                | Khối 5 truyền thêm `callbacks=[...]`                                           | hai notebook trong `4. Training Utilities`               |
| Segmentation                | Khối 3 bỏ `Flatten`, giữ đầu ra theo từng pixel                             | `1_segnet`                                               |
| Không dùng Keras          | Thay khối 3–4 bằng sklearn                                                       | `Iris_Bayesian_decision_making`                          |

### 2.3. Bảng số ô code theo notebook

| Notebook                           | Ô code |
| ---------------------------------- | ------: |
| `getting_started`                |       4 |
| `Iris_Bayesian_decision_making`  |       6 |
| `MNIST_MLP`                      |      27 |
| `Func_apxm_MLP`                  |       8 |
| `1_MNIST_CNN`                    |      31 |
| `2_Human_Gender_CNN`             |      12 |
| `3_Emotion_Reg_CNN`              |      12 |
| `MNIST_CNN_LSTM`                 |       9 |
| `2_Human_Gender_CNN` (utilities) |      14 |
| `3_Emotion_Reg_CNN` (utilities)  |      13 |
| `1_segnet`                       |      12 |
| `2_obj_detection`                |       9 |
| `colab_getting_started`          |       9 |

---

## 3. Chi tiết từng folder

### 3.1. folder `0. Getting Started`

Gồm hai notebook nhập môn: kiểm tra môi trường TensorFlow và một ví dụ phân loại cổ điển bằng scikit-learn.

#### 3.1.1. `getting_started.ipynb`

**Mục đích:** kiểm tra phiên bản TensorFlow và phần cứng tính toán (GPU/CPU) trước khi chạy các mô hình lớn.

**Code chính:**

```python
import tensorflow as tf

print(tf.__version__)

gpus = tf.config.list_physical_devices('GPU')
print(gpus if gpus else 'No GPU detected, running on CPU')
```

#### 3.1.2. `Iris_Bayesian_decision_making.ipynb`

**Mục đích:** phân loại hoa Iris bằng Naive Bayes (GaussianNB), đồng thời minh họa cách ước lượng thủ công mean vector và covariance matrix của từng lớp.

**Dữ liệu:** 150 mẫu, 4 đặc trưng, 3 lớp; chia ngẫu nhiên 60% train và 40% test.

**Code chính:**

```python
from sklearn import datasets
from sklearn.naive_bayes import GaussianNB
import numpy as np

iris = datasets.load_iris()

# Chọn ngẫu nhiên 60% làm train, phần còn lại làm test
train_indx = np.random.choice(range(0, 150), int(iris.target.shape[0] / 100 * 60), replace=False)
test_indx = np.array([i for i in np.arange(0, 150, 1) if i not in train_indx])

x_train, y_train = iris.data[train_indx], iris.target[train_indx]
x_test, y_test = iris.data[test_indx], iris.target[test_indx]

# Ước lượng tham số cho từng lớp
mu_0 = np.mean(x_train[y_train == 0], axis=0)
sigma_0 = np.cov(x_train[y_train == 0], rowvar=0)

# Huấn luyện và đánh giá
gnb = GaussianNB()
y_pred = gnb.fit(x_train, y_train).predict(x_test)
print('Testing classification accuracy: %.4f' % ((y_test == y_pred).sum() / x_test.shape[0]))
```

Đây là notebook duy nhất không dùng Keras. Phần ước lượng `mu`/`sigma` chỉ để minh họa; mô hình thực tế là `GaussianNB`.

---

### 3.2. folder `1. MLP`

Gồm hai notebook về mạng nơ-ron nhiều tầng (MLP): một bài phân loại ảnh và một bài xấp xỉ hàm.

#### 3.2.1. `MNIST_MLP.ipynb`

**Mục đích:** nhận dạng chữ số viết tay MNIST bằng MLP.

**Dữ liệu:** 60.000 ảnh train và 10.000 ảnh test, kích thước 28×28, 10 lớp.

**Mô hình:** Flatten → Dense(512) → Dropout → Dense(512) → Dropout → Dense(10, softmax).

**Code chính:**

```python
from tensorflow import keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Input, Flatten, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import SGD

num_classes = 10
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.reshape(60000, 28, 28).astype('float32') / 255
x_test = x_test.reshape(10000, 28, 28).astype('float32') / 255
y_train = keras.utils.to_categorical(y_train, num_classes)
y_test = keras.utils.to_categorical(y_test, num_classes)

input_image = Input(shape=(28, 28), name='Input')
x = Flatten(name='flatten')(input_image)

x = Dense(units=512, activation='relu', name='fc1')(x)
x = Dropout(rate=0.2, name='dropout1')(x)
x = Dense(units=512, activation='relu', name='fc2')(x)
x = Dropout(rate=0.2, name='dropout2')(x)

output_label = Dense(units=num_classes, activation='softmax', name='fc3_10ways_softmax')(x)
model = Model(inputs=input_image, outputs=output_label, name='mnist_mlp')

model.compile(loss='categorical_crossentropy',
              optimizer=SGD(learning_rate=0.01),
              metrics=['accuracy'])

history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    batch_size=128,
                    epochs=30)

score = model.evaluate(x_test, y_test)
print('Test loss:', score[0])
print('Test accuracy:', score[1])
```

Notebook còn tạo một mô hình mới lấy đầu ra của lớp `fc2` để xem vector đặc trưng của một ảnh:

```python
model1 = Model(inputs=model.input,
               outputs=[model.get_layer("fc2").output, model.output])
y_feat, y_pred = model1.predict(np.expand_dims(test_img, axis=0))
```

Đây là ví dụ MLP cơ bản nhất; các lớp `fc1`, `fc2` được đặt tên để tái sử dụng cho phần trích đặc trưng.

#### 3.2.2. `Func_apxm_MLP.ipynb`

**Mục đích:** dùng MLP để xấp xỉ hàm mật độ xác suất Gaussian 2 chiều. Notebook cũng khảo sát ảnh hưởng của số mẫu train (A), số nút ẩn (B) và số epoch (C).

**Dữ liệu:** lưới điểm trong miền [-3, 3] × [-3, 3]; label là giá trị PDF tại mỗi điểm.

**Code chính:**

```python
from scipy.stats import multivariate_normal

A = 32j
x1, x2 = np.mgrid[-3.0:3.0:A, -3.0:3.0:A]
x1x2 = np.column_stack([x1.flat, x2.flat])

mu = np.array([0.0, 0.0])
covariance = np.diag([1, 1])
y = multivariate_normal.pdf(x1x2, mean=mu, cov=covariance)

x_train, y_train = x1x2, y.reshape(-1)

def gauss_mlp(B=16):
    inp = Input(shape=(2,), name='Input')
    x = Dense(units=B, activation='sigmoid', name='fc')(inp)
    out = Dense(units=1, activation='sigmoid', name='gauss_apxm')(x)
    return Model(inputs=inp, outputs=out, name='gauss_mlp')

model = gauss_mlp(B=16)
model.compile(loss='mean_squared_error', optimizer=SGD(learning_rate=0.01))
model.fit(x_train, y_train, validation_data=(x_test, y_test),
          batch_size=128, epochs=100, verbose=0)
```

**Khảo sát siêu tham số:**

```python
for A in np.arange(100, 1001, 100):
    sel_indx = np.random.choice(range(1, 1001), size=A, replace=False)
    model.fit(x_train[sel_indx], y_train[sel_indx],
              validation_data=(x_test, y_test),
              batch_size=128, epochs=C, verbose=0)
    train_error.append(model.evaluate(x_train, y_train, verbose=0))
    test_error.append(model.evaluate(x_test, y_test, verbose=0))
```

Đây là bài hồi quy (không có softmax); đầu ra là một số trong khoảng [0, 1] do hàm sigmoid.

---

### 3.3. folder `2. CNN + MLP`

Gồm ba notebook dùng CNN kết hợp tầng fully-connected: MNIST, giới tính và cảm xúc.

#### 3.3.1. `1_MNIST_CNN.ipynb`

**Mục đích:** phân loại MNIST bằng CNN, sau đó trực quan hóa đặc trưng bằng PCA.

**Mô hình:** 3 block Conv2D + MaxPooling2D + Dropout, sau đó Flatten và 2 lớp Dense.

**Code chính:**

```python
input_image = Input(shape=(28, 28, 1), name='Input')

x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', name='conv1')(input_image)
x = MaxPooling2D(pool_size=(2, 2), name='pool1')(x)
x = Dropout(rate=0.2, name='conv_dropout1')(x)

x = Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu', name='conv2')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool2')(x)
x = Dropout(rate=0.2, name='conv_dropout2')(x)

x = Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu', name='conv3')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool3')(x)
x = Dropout(rate=0.2, name='conv_dropout3')(x)

x = Flatten(name='flatten')(x)
x = Dense(units=512, activation='relu', name='fc1')(x)
x = Dropout(rate=0.2, name='fc_dropout1')(x)
x = Dense(units=512, activation='relu', name='fc2')(x)
x = Dropout(rate=0.2, name='fc_dropout2')(x)

output_label = Dense(units=10, activation='softmax', name='fc3_10ways_softmax')(x)
model = Model(inputs=input_image, outputs=output_label, name='mnist_cnn')

model.compile(loss='categorical_crossentropy',
              optimizer=SGD(learning_rate=0.01),
              metrics=['accuracy'])
history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    batch_size=128, epochs=30)
```

**Trực quan hóa bằng PCA:**

```python
from sklearn.decomposition import PCA
import seaborn as sns

# Lấy đặc trưng của lớp fc2
model_fc2 = Model(inputs=model.input,
                  outputs=model.get_layer("fc2").output)
y_feat = model_fc2.predict(x_train)
fc2_pca = PCA(n_components=2).fit_transform(y_feat)

sns.scatterplot(x=fc2_pca[:, 0], y=fc2_pca[:, 1], hue=data_lbl, palette='viridis')
```

Notebook minh họa hai cách xem đặc trưng: lấy đầu ra `fc2` và lấy đầu ra `pool3` sau `GlobalAveragePooling2D`.

#### 3.3.2. `2_Human_Gender_CNN.ipynb`

**Mục đích:** phân loại giới tính (nam/nữ) từ ảnh khuôn mặt 64×64.

**Dữ liệu:** hai file `.npy` (train 11.938 ảnh, validation 5.968 ảnh), label one-hot 2 lớp. Ảnh được xoay bằng `np.rot90`.

**Mô hình:** 5 block conv (16 → 32 → 64 → 128 → 256 kênh), mỗi block có 2–3 lớp Conv2D, một MaxPooling2D và Dropout; sau đó Flatten và 2 lớp Dense(1024).

**Code chính:**

```python
x_train = np.load('64_64_11938_4098_train_x_onehot.npy')
y_train = np.load('64_64_11938_4098_train_y_onehot.npy')
x_train = np.rot90(x_train, k=3, axes=(1, 2))

x_test = np.load('64_64_5968_4098_val_x_onehot.npy')
y_test = np.load('64_64_5968_4098_val_y_onehot.npy')
x_test = np.rot90(x_test, k=3, axes=(1, 2))

input_image = Input(shape=(64, 64, 1), name='Input')

# Block 1: 2 lớp conv 16 kênh
x = Conv2D(16, (3, 3), padding='same', activation='relu', name='conv1_1')(input_image)
x = Conv2D(16, (3, 3), padding='same', activation='relu', name='conv1_2')(x)
x = MaxPooling2D((2, 2), name='pool1')(x)
x = Dropout(rate=0.2, name='conv_dropout1')(x)

# Các block 2–5 lần lượt dùng 32, 64, 128, 256 kênh
# (mỗi block: 3 lớp conv + MaxPooling2D + Dropout)

x = Flatten(name='flatten')(x)
x = Dense(units=1024, activation='relu', name='fc1')(x)
x = Dropout(rate=0.2, name='fc_dropout1')(x)
x = Dense(units=1024, activation='relu', name='fc2')(x)
x = Dropout(rate=0.2, name='fc_dropout2')(x)
output_label = Dense(units=2, activation='softmax', name='output')(x)

model = Model(inputs=input_image, outputs=output_label, name='gender_cnn')
model.compile(loss='categorical_crossentropy',
              optimizer=Adam(learning_rate=1e-4),
              metrics=['accuracy'])
history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    batch_size=128, epochs=30)
```

**Hàm đổi label:**

```python
def int2gender(num):
    return 'female' if num == 0 else 'male'
```

#### 3.3.3. `3_Emotion_Reg_CNN.ipynb`

**Mục đích:** phân loại 7 cảm xúc trên bộ FER2013: angry, disgust, fear, happy, sad, surprise, neutral.

**Dữ liệu:** hai file CSV one-hot; mỗi dòng gồm 2.304 giá trị điểm ảnh (48×48) và 7 cột label.

**Mô hình:** các block Conv2D (64 → 128 → 218 kênh) + MaxPooling2D + Dropout, sau đó Flatten, Dense(1024), Dense(7, softmax).

**Code chính:**

```python
trainingset = np.loadtxt('fer2013_training_onehot.csv', delimiter=',')
testingset = np.loadtxt('fer2013_publictest_onehot.csv', delimiter=',')

n_inputs, n_classes = 2304, 7
x_training = trainingset[:, :n_inputs].reshape(-1, 48, 48, 1)
y_training = trainingset[:, n_inputs:n_inputs + n_classes]
x_testing = testingset[:, :n_inputs].reshape(-1, 48, 48, 1)
y_testing = testingset[:, n_inputs:n_inputs + n_classes]

input_image = Input(shape=(48, 48, 1), name='Input')

x = Conv2D(64, (3, 3), padding='same', activation='relu', name='conv1_1')(input_image)
x = Conv2D(64, (3, 3), padding='valid', activation='relu', name='conv1_2')(x)
x = MaxPooling2D((2, 2), name='pool1')(x)
x = Dropout(rate=0.25, name='conv_dropout1')(x)

x = Conv2D(128, (3, 3), padding='same', activation='relu', name='conv2_1')(x)
x = Conv2D(128, (3, 3), padding='valid', activation='relu', name='conv2_2')(x)
x = Conv2D(218, (3, 3), padding='same', activation='relu', name='conv2_3')(x)
x = Conv2D(218, (3, 3), padding='valid', activation='relu', name='conv2_4')(x)
x = MaxPooling2D((2, 2), name='pool2')(x)
x = Dropout(rate=0.25, name='conv_dropout2')(x)

x = Flatten(name='flatten')(x)
x = Dense(units=1024, activation='relu', name='fc1')(x)
x = Dropout(rate=0.5, name='fc_dropout1')(x)
output_label = Dense(units=n_classes, activation='softmax', name='fc3_7ways_softmax')(x)

model = Model(inputs=input_image, outputs=output_label, name='emo_cnn')
model.compile(loss='categorical_crossentropy',
              optimizer=Adam(learning_rate=1e-4),
              metrics=['accuracy'])
history = model.fit(x_training, y_training,
                    validation_data=(x_testing, y_testing),
                    batch_size=128, epochs=15)
```

**Đổi label dự đoán sang tên cảm xúc:**

```python
def get_emotion(ohv):
    names = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    return names[np.argmax(ohv)]
```

Dữ liệu được thêm chiều kênh để có dạng `(48, 48, 1)`. Notebook dùng `np.loadtxt` nên lần đọc CSV đầu tiên khá chậm và tốn RAM; dữ liệu cũng chưa được chuẩn hóa về [0, 1].

---

### 3.4. folder `3. CNN + LSTM`

#### 3.4.1. `MNIST_CNN_LSTM.ipynb`

**Mục đích:** không phân loại từng ảnh mà **tính tổng các chữ số** trong một chuỗi 8 ảnh MNIST.

**Dữ liệu:** mỗi mẫu là 8 ảnh 28×28 (các ảnh không dùng được đệm bằng 0); label là tổng các chữ số.

**Mô hình:** `TimeDistributed(CNN)` để xử lý từng ảnh, sau đó hai lớp `LSTM(128)`, cuối cùng `Dense(1)`.

**Code tạo dữ liệu:**

```python
maxToAdd, size = 8, 28
x_train = np.zeros((n_train, maxToAdd, size, size, 1))

for i in range(n_train):
    numToAdd = int(np.ceil(np.random.rand() * maxToAdd))
    indices = np.random.choice(X_train_raw.shape[0], size=numToAdd)
    x_train[i, :numToAdd, :, :, 0] = X_train_raw[indices]
    y_train.append(np.sum(y_train_temp[indices]))
```

**Code mô hình:**

```python
input_image = Input(shape=(maxToAdd, 28, 28, 1), name='Input')

x = TimeDistributed(Conv2D(64, (3, 3), padding='same', activation='relu'), name='conv1')(input_image)
x = TimeDistributed(MaxPooling2D((2, 2)), name='pool1')(x)
x = TimeDistributed(Dropout(rate=0.2), name='conv_dropout1')(x)

# Lặp lại với 128 và 256 kênh
x = TimeDistributed(Flatten(), name='flatten')(x)

x = LSTM(units=128, return_sequences=True, name='lstm1')(x)
x = LSTM(units=128, return_sequences=False, name='lstm2')(x)
x = Dropout(rate=0.22, name='lstm_dropout')(x)
output_label = Dense(units=1, name='output')(x)

model = Model(inputs=input_image, outputs=output_label, name='cnn_lstm')
model.compile(loss='mean_absolute_error', optimizer=SGD(learning_rate=0.01))
history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    batch_size=128, epochs=30)
```

Đây là bài hồi quy nên không dùng softmax; chi phí bộ nhớ lớn vì tensor train có kích thước `(60000, 8, 28, 28, 1)`.

---

### 3.5. folder `4. Training Utilities`

Hai notebook lặp lại mô hình của folder `2` nhưng thêm các kỹ thuật huấn luyện.

#### 3.5.1. `2_Human_Gender_CNN.ipynb`

**Mục đích:** thêm `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau` và `TensorBoard` vào bài phân loại giới tính.

**Code chính:**

```python
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard

check_pointer = ModelCheckpoint(
    monitor='val_loss', save_best_only=True, filepath='best.keras')

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', factor=0.1, patience=5, min_lr=0.0001)

tf_board = TensorBoard(log_dir='./logs')

model.compile(loss='categorical_crossentropy',
              optimizer=Adam(learning_rate=1e-3),
              metrics=['accuracy'])

model.fit(x_train, y_train,
          validation_data=(x_test, y_test),
          batch_size=128,
          epochs=100000,          # EarlyStopping sẽ dừng sớm
          callbacks=[check_pointer, early_stopping, reduce_lr, tf_board])

# Nạp lại trọng số tốt nhất
model.load_weights('best.keras')
model.evaluate(x_test, y_test)
```

`epochs`   được để rất lớn vì code có thêm `EarlyStopping` chịu trách nhiệm dừng. Ảnh chụp `checkpoints.PNG` và `tfboard.PNG` minh họa kết quả.

#### 3.5.2. `3_Emotion_Reg_CNN.ipynb`

**Mục đích:** thêm augmentation dữ liệu và EarlyStopping cho bài phân loại cảm xúc.

**Augmentation:** xoay ±45°, dịch ngang/dọc 20%, lật ngang. Trong Keras 3, dùng các lớp `Random*` thay cho `ImageDataGenerator`.

**Code chính:**

```python
import tensorflow as tf
from keras.callbacks import EarlyStopping

data_augmentation = keras.Sequential([
    keras.layers.RandomRotation(0.125),          # 0.125 * 360 = 45 độ
    keras.layers.RandomTranslation(0.2, 0.2),
    keras.layers.RandomFlip('horizontal')])

def augment(x, y):
    return data_augmentation(x, training=True), y

train_ds = tf.data.Dataset.from_tensor_slices((x_training, y_training))
train_ds = train_ds.shuffle(1000).batch(128).map(augment)

early_stopping = EarlyStopping(monitor='val_loss', patience=5)

model.compile(loss='categorical_crossentropy',
              optimizer=Adam(learning_rate=1e-4),
              metrics=['accuracy'])

model.fit(train_ds,
          validation_data=(x_testing, y_testing),
          epochs=100,
          callbacks=[early_stopping])
```

Augmentation chỉ áp dụng cho tập train; tập validation giữ nguyên để đánh giá khách quan.

---

### 3.6. folder `5. Others`

#### 3.6.1. `1_segnet.ipynb`

**Mục đích:** phân đoạn bàn tay từ ảnh độ sâu (depth image) bằng kiến trúc SegNet. Đầu ra là label cho từng pixel: lòng bàn tay, 5 ngón và nền (7 lớp).

**Dữ liệu:** 2.450 ảnh train và 1.050 ảnh test; ảnh depth đi kèm ảnh label màu. Ảnh được resize về 96×96.

**Tiền xử lý:** đọc ảnh depth và ảnh label, chuyển label màu sang one-hot 7 lớp.

```python
def prepare_segnet_data(root_path):
    loi = os.listdir(root_path)
    data_x = np.zeros((len(loi), 96, 96, 1))
    data_y = np.zeros((len(loi), 96, 96, n_classes), dtype=np.uint8)

    for im_ind, fn in enumerate(loi):
        img = np.uint8(resize(imread(os.path.join(root_path, fn)),
                              (96, 96), order=0, mode='constant', preserve_range=True))
        img = np.expand_dims(img, axis=2)

        labels_fn = os.path.join(root_path, fn).replace('depth', 'labels')
        label = gray2classes(imread(labels_fn), img_h=96, img_w=96, n_classes=7)

        data_x[im_ind] = img
        data_y[im_ind] = label

    return data_x, data_y.reshape(len(loi), 96 * 96, n_classes)
```

**Mô hình:** encoder gồm các block Conv2D + BatchNormalization + ReLU + MaxPooling2D (64 → 128 → 256 → 512 → 512 kênh); decoder gồm UpSampling2D + Conv2D + BatchNormalization + ReLU; cuối cùng là Conv2D 1×1 với 7 kênh, Reshape và Softmax.

```python
encoding_layers = [
    Conv2D(64, (3, 3), padding='same', input_shape=(96, 96, 1)),
    BatchNormalization(), Activation('relu'),
    Conv2D(64, (3, 3), padding='same'),
    BatchNormalization(), Activation('relu'),
    MaxPooling2D(),
    # ... các block 128, 256, 512, 512
]

decoding_layers = [
    UpSampling2D(),
    Conv2D(512, (3, 3), padding='same'),
    BatchNormalization(), Activation('relu'),
    # ... các block 512, 256, 128, 64
    Conv2D(n_classes, (1, 1), padding='valid'),
    BatchNormalization(),
]

autoencoder = models.Sequential()
for layer in encoding_layers:
    autoencoder.add(layer)
for layer in decoding_layers:
    autoencoder.add(layer)

autoencoder.add(Reshape((n_classes, img_h * img_w)))
autoencoder.add(Permute((2, 1)))
autoencoder.add(Activation('softmax'))

autoencoder.compile(loss='categorical_crossentropy',
                    optimizer=Adam(learning_rate=1e-4),
                    metrics=['accuracy'])
autoencoder.fit(x_train, y_train,
                validation_data=(x_test, y_test),
                batch_size=8, epochs=15)
```

**Hiển thị kết quả:**

```python
segnet_out = autoencoder.predict(np.expand_dims(np.expand_dims(x_test[ran_ind, :, :, 0], axis=0), axis=3))
segnet_rgb = class_to_rgb(np.argmax(segnet_out.reshape(96, 96, 7), axis=2))
plt.imshow(segnet_rgb)
```

Đây là bài segmentation, đầu ra không phải một label cho cả ảnh mà là label cho từng pixel. Batch sizeĐ nhỏ (8) vì mô hình khá nặng.

#### 3.6.2. `2_obj_detection.ipynb`

**Mục đích:** phát hiện vị trí ô tô trong ảnh bằng một mạng fully-convolutional. Mô hình học một heatmap: vùng có ô tô cho giá trị gần +1, vùng không có cho giá trị gần −1.

**Dữ liệu:** 8.792 ảnh xe và 8.968 ảnh không phải xe, kích thước 64×64×3; label +1/−1.

**Code chính:**

```python
cars = glob.glob("./data/obj_detection/vehicles/*/*.png")
non_cars = glob.glob("./data/obj_detection/non-vehicles/*/*.png")

Y = np.concatenate([np.ones(len(cars)), np.zeros(len(non_cars)) - 1])
X = np.array([imread(name) for name in cars + non_cars])

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.30)

def get_conv(input_shape=(64, 64, 3), filename=None):
    model = Sequential()
    model.add(Lambda(lambda x: x / 127.5 - 1., input_shape=input_shape))
    model.add(Conv2D(10, (3, 3), activation='relu', padding='same', name='conv1'))
    model.add(Conv2D(10, (3, 3), activation='relu', padding='same', name='conv2'))
    model.add(MaxPooling2D(pool_size=(8, 8)))
    model.add(Dropout(0.25))
    model.add(Conv2D(128, (8, 8), activation='relu', name='dense1'))
    model.add(Dropout(0.5))
    model.add(Conv2D(1, (1, 1), activation='tanh', name='dense2'))
    if filename:
        model.load_weights(filename)
    return model

model = get_conv()
model.add(Flatten())
model.compile(loss='mse', optimizer='adam', metrics=['accuracy'])
model.fit(X_train, Y_train, batch_size=128, epochs=5,
          validation_data=(X_test, Y_test))
model.save_weights("localize.weights.h5")
```

**Dự đoán trên ảnh lớn:** mô hình được nạp lại với đầu vào kích thước linh hoạt `(None, None, 3)`, nên có thể chạy trên ảnh lớn hơn 64×64 và tạo heatmap.

```python
heatmodel = get_conv(input_shape=(None, None, 3), filename="localize.weights.h5")

def locate():
    data = imread("test.jpg")
    heatmap = heatmodel.predict(data.reshape(1, data.shape[0], data.shape[1], data.shape[2]))
    sel_heatmap = heatmap[0, :, :, 0] > 0.99
    # Vẽ khung quanh các ô có giá trị > 0.99
    return heatmap[0, :, :, 0], sel_heatmap, data
```

Đây là ví dụ object detection đơn giản không dùng anchor box, chất lượng phụ thuộc nhiều vào ngưỡng 0.99 và dữ liệu huấn luyện.

---

### 3.7. Notebook gốc `colab_getting_started.ipynb`

**Mục đích:** hướng dẫn dùng Google Colab: kiểm tra phần cứng, cài thư viện, mount Google Drive và đọc ảnh từ Drive.

**Code chính:**

```python
# Cài thư viện
!pip install torch torchvision

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Đọc và hiển thị một ảnh từ Drive
import matplotlib.pyplot as plt
import cv2

img = cv2.imread('drive/My Drive/CNU/gender_prediction/datasets/additional_testing_imgs/kim.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.imshow(img)
plt.axis('off')
plt.show()
```

Notebook này chỉ để minh họa môi trường Colab.

---

## 4. Tổng kết phần mô tả

- Toàn bộ dự án dùng chung một quy trình 6 khối: import → dữ liệu → mô hình → compile → huấn luyện → đánh giá.
- Sự khác nhau giữa các notebook nằm ở dữ liệu, kiến trúc mô hình và hàm mất mát:
  - Phân loại ảnh: CNN + `softmax` + `categorical_crossentropy`.
  - Hồi quy: MLP/CNN/LSTM + `mse` hoặc `mae`, không có `softmax`.
  - Segmentation: CNN encoder–decoder, đầu ra theo từng pixel.
- Hai notebook trong `4. Training Utilities` không thêm mô hình mới mà thêm kỹ thuật huấn luyện (checkpoint, early stopping, giảm learning rate, TensorBoard, augmentation).

---

## 5. Khác biệt cơ bản giữa PyTorch và TensorFlow/Keras

Khác biệt chủ yếu giữa hai framework nằm ở **mức độ trừu tượng** và ở việc **ai chịu trách nhiệm cho công đoạn nào**:

- **Keras/TensorFlow** theo triết lý declarative: người dùng mô tả mô hình và quá trình huấn luyện ở mức cao, framework tự tạo đồ thị tính toán, tự chọn phần cứng, tự quản lý vòng lặp huấn luyện và các callback.
- **PyTorch** theo triết lý imperative / define-by-run: đồ thị tính toán được tạo ở mỗi lần gọi `forward`, còn người viết phải tự triển khai vòng huấn luyện, tự chuyển phần cứng, tự bật/tắt chế độ `train`/`eval` và tự quản lý gradient.

Sự khác biệt này không chỉ là cú pháp mà còn ảnh hưởng đến **khả năng debug, tính tái lập, chi phí chuyển đổi mô hình** và **mức độ kiểm soát quá trình tối ưu**. Các mục dưới đây lần lượt phân tích từng khía cạnh của nó.

### 5.1. Functional API và nn.Module

Keras dùng **Functional API**: mỗi lớp là một hàm nhận tensor và trả về tensor, còn mô hình là một đồ thị có hướng không chu trình được khai báo rõ ràng qua `inputs`/`outputs`.

```python
input_image = Input(shape=(28, 28, 1))
x = Conv2D(64, 3, padding="same", activation="relu")(input_image)
x = MaxPooling2D(2)(x)
out = Dense(10, activation="softmax")(Flatten()(x))
model = Model(inputs=input_image, outputs=out)
```

PyTorch dùng lớp con của `nn.Module`: khai báo các **submodule** trong `__init__`, rồi viết luồng dữ liệu trong `forward`. Đồ thị tính toán chỉ tồn tại trong lúc `forward` chạy và được dựng lại ở mỗi lần gọi (define-by-run).

```python
class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.out = nn.Linear(8 * 14 * 14, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        return self.out(torch.flatten(x, 1))

model = MNISTCNN()
```

Xét về khả năng biểu diễn, hai cách này tương đương: cả hai đều mô tả **cùng một chuỗi phép biến đổi** từ ảnh đầu vào đến logits. Khác biệt nằm ở **thời điểm dựng đồ thị** và **cách tham số được đăng ký**:

- Trong Keras, trọng số chỉ được tạo khi lớp được gọi lần đầu (lazy build), nên kích thước tham số phụ thuộc vào shape đầu vào.
- Trong PyTorch, `nn.Module` đăng ký tham số ngay khi khởi tạo submodule; do đó kích thước đầu vào của lớp `Linear` phải được tính thủ công (`8 * 14 * 14`). Điều này buộc người viết phải hiểu rõ luồng shape qua từng tầng — một lợi thế khi cần kiểm soát kiến trúc, nhưng cũng là nguồn lỗi phổ biến khi sửa mạng.

Ngoài ra, `forward` của PyTorch cho phép chèn logic tùy ý (rẽ nhánh, vòng lặp, gọi hàm phụ), nên rất thuận lợi cho các kiến trúc có luồng điều khiển động. Ngược lại, Functional API của Keras giả định đồ thị tĩnh — phù hợp để xuất mô hình sang các runtime suy luận (TFLite, ONNX, TF Serving) nhưng kém linh hoạt hơn khi cần thay đổi hành vi theo batch.

### 5.2. NHWC và NCHW

Keras/TF mặc định dùng **NHWC** (kênh ở cuối), còn PyTorch mặc định dùng **NCHW** (kênh ở đầu):

- **NHWC** thuận lợi cho CPU và các backend tối ưu theo hàng (row-major) khi các kênh nằm sát nhau, đồng thời phù hợp với Tensor Core trên GPU ở một số phiên bản TF.
- **NCHW** thuận lợi cho các kernel cuDNN trên GPU NVIDIA, nơi phép tích chập được tối ưu theo layout kênh-đầu.

Hệ quả thực nghiệm là khi chuyển dữ liệu giữa hai framework, cần `permute`/`transpose` đúng trục; nếu không, mô hình vẫn chạy nhưng **học sai** (ví dụ tích chập được áp lên trục kênh thay vì trục không gian). Trong code, việc chuyển đổi này được đóng gói trong `NumpyImageDataset`:

```python
# Keras: (N, 64, 64, 1)
x_train = np.load("train_x.npy")

# PyTorch: (N, 1, 64, 64)
train_set = NumpyImageDataset(x_train, y_train, normalize=True)  # bên trong permute
```

Một chi tiết số học quan trọng là `torch.as_tensor` **không nhận mảng có stride âm** (ví dụ kết quả của `np.rot90`, `x[::-1]`, hoặc một số phép augmentation). Nguyên nhân là tensor của PyTorch yêu cầu layout bộ nhớ liên tục theo một chiều xác định; stride âm vi phạm giả định đó và có thể gây lỗi hoặc hành vi không xác định. Vì vậy helper dùng `np.ascontiguousarray` trước khi tạo tensor.

### 5.3. one-hot và index

Keras thường dùng one-hot + `categorical_crossentropy` trong khi PyTorch dùng label số nguyên + `CrossEntropyLoss`.

```python
# Keras
y_train = keras.utils.to_categorical(y_train, 10)
model.compile(loss="categorical_crossentropy", ...)

# PyTorch
criterion = nn.CrossEntropyLoss()   # nhận logits và label long
loss = criterion(model(x), y)        # y là (B,), không phải one-hot
```

Xét về mặt toán học, hai cách tính **cùng một đại lượng**:

$$
\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B}\log p_\theta(y_i \mid x_i)
$$

Khác biệt nằm ở cách biểu diễn label và ở vị trí đặt softmax:

- `categorical_crossentropy` của Keras nhận **xác suất đã qua softmax** (do đó lớp cuối trong ví dụ Keras dùng `activation="softmax"`).
- `CrossEntropyLoss` của PyTorch nhận **logits thô** và tích hợp softmax + log bên trong bằng công thức ổn định số học (log-sum-exp). Vì vậy lớp cuối của mô hình PyTorch **không** trả về logits thay vì softmax.

Việc tính `log(softmax(z))` trực tiếp có thể underflow khi logits lớn, còn log-sum-exp tránh được điều này. Hệ quả thực nghiệm là nếu vô tình thêm softmax vào lớp cuối của PyTorch rồi vẫn dùng `CrossEntropyLoss`, mô hình sẽ bị **softmax hai lần**, gradient bị nén và hội tụ kém — một lỗi phổ biến khi chuyển code từ Keras sang PyTorch.

### 5.4. vòng lặp

Keras gói toàn bộ vòng lặp trong `fit`:

```python
history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    batch_size=128, epochs=30)
```

PyTorch yêu cầu người viết tự triển khai từng bước:

```python
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        for x, y in test_loader:
            ...
```

Xét về thuật toán, `fit` và đoạn vòng lặp trên thực hiện **cùng một quy trình**: duyệt epoch → duyệt batch → lan truyền xuôi → tính loss → lan truyền ngược → cập nhật tham số → đánh giá trên validation. Khác biệt nằm ở **mức độ kiểm soát**:

- `fit` che giấu thứ tự `zero_grad` → `forward` → `backward` → `step`, cũng như việc chuyển `train`/`eval` và `torch.no_grad()`.
- Vòng lặp PyTorch buộc người viết gọi đúng thứ tự. Ba lỗi kinh điển nếu bỏ bước: (i) quên `zero_grad` khiến gradient cộng dồn qua các batch; (ii) quên `model.eval()` khiến BatchNorm/Dropout chạy ở chế độ huấn luyện lúc đánh giá; (iii) quên `torch.no_grad()` khiến đồ thị tính toán vẫn được dựng, tốn bộ nhớ và chậm.

Đổi lại, vòng lặp thủ công cho phép **can thiệp ở mức batch**: gradient clipping, accumulating gradient, huấn luyện đối kháng, tính metric từng batch, hoặc dừng sớm dựa trên điều kiện tùy biến — những việc mà `fit` chỉ hỗ trợ qua callback.

### 5.5. Sử dụng phần cứng

Keras/TF tự đặt mô hình và tensor lên GPU/CPU khả dụng. Ngược lại, PyTorch yêu cầu người viết chọn và chuyển phần cứng:

```python
device = get_device()          # CUDA -> Intel XPU -> CPU
model = model.to(device)
x = x.to(device)
```

Việc chuyển phần cứng trong PyTorch là **bắt buộc** vì tensor mặc định nằm trên CPU; nếu model ở GPU mà input ở CPU, phép toán sẽ báo lỗi device mismatch. `get_device()` trong `torch_common.py` đóng gói logic chọn phần cứng theo thứ tự ưu tiên **CUDA → Intel XPU → CPU**, nhờ đó các notebook không lặp lại logic này và hành vi được nhất quán giữa các môi trường.

Xét về hệ quả kỹ thuật, việc tự chuyển phần cứng có hai mặt: (i) người viết **ý thức được chi phí** copy H2D/D2H, tránh chuyển phần cứng trong vòng lặp batch; (ii) dễ tái lập trên môi trường không có GPU — điều mà cơ chế tự động của TF đôi khi che khuất.

### 5.6. Callback và lưu mô hình

Keras có callback sẵn trong khi đấy PyTorch phải viết trong vòng lặp.

| Việc cần làm           | Keras                                     | PyTorch                                        |
| ------------------------- | ----------------------------------------- | ---------------------------------------------- |
| Lưu mô hình tốt nhất | `ModelCheckpoint("best.keras")`         | `torch.save(model.state_dict(), "best.pt")`  |
| Dừng sớm                | `EarlyStopping(patience=5)`             | biến `bad_epochs`, dừng khi đủ patience  |
| Giảm learning rate       | `ReduceLROnPlateau`                     | `torch.optim.lr_scheduler.ReduceLROnPlateau` |
| TensorBoard               | `TensorBoard(log_dir=...)`              | `SummaryWriter(log_dir=...)`                 |
| Tăng cường dữ liệu   | `ImageDataGenerator` / lớp `Random*` | `torchvision.transforms` trong `Dataset`   |

Xét về bản chất, callback của Keras là **hook** được gọi tại các điểm cố định của vòng huấn luyện (on_epoch_end, on_batch_end, …). PyTorch không có cơ chế hook mặc định ở cấp vòng lặp, nên các hành vi tương đương phải được cài đặt thủ công. Sự khác biệt này ảnh hưởng đến **tính tái lập**: hành vi callback của Keras được kiểm thử kỹ và nhất quán, còn logic tự viết trong PyTorch cần được kiểm tra cẩn thận (ví dụ: lưu `state_dict` hay lưu cả `optimizer.state_dict()`; có lưu `epoch`/`best_metric` để resume đúng không).

Một điểm quan trọng về lưu mô hình là `torch.save(model.state_dict(), ...)` chỉ lưu **trọng số**, không lưu kiến trúc. Muốn nạp lại phải khởi tạo đúng lớp `nn.Module` rồi gọi `load_state_dict`. Ngược lại, định dạng `.keras` lưu cả kiến trúc và trọng số, thuận tiện cho việc chia sẻ nhưng ít linh hoạt hơn khi cần thay đổi một phần mô hình.

### 5.7. Trích đặc trưng và dự đoán

```python
# Keras: tạo model mới lấy đầu ra của một lớp
model_fc2 = Model(inputs=model.input, outputs=model.get_layer("fc2").output)
features = model_fc2.predict(x_train)

# PyTorch: thêm hàm vào nn.Module
features = model.forward_features(x_train.to(device)).cpu().numpy()
```

Keras trích đặc trưng bằng cách **tạo một mô hình mới** có đầu ra là lớp mong muốn. Cách này tận dụng tính chất DAG của Functional API: bất kỳ tensor trung gian nào cũng có thể trở thành output. PyTorch không có khái niệm "mô hình con" mặc định, nên thường thêm một phương thức (`forward_features`) trả về đặc trưng trước lớp phân loại. Xét về mặt toán học, hai cách tương đương; khác biệt là Keras tạo **đối tượng mới**, còn PyTorch **tái sử dụng cùng bộ tham số** qua một entry point khác.

Về dự đoán, Keras dùng `model.predict`, tự chuyển `train`/`eval` và tự bọc `no_grad`. PyTorch yêu cầu gọi `model.eval()` + `torch.no_grad()` rõ ràng — nếu thiếu, BatchNorm dùng thống kê batch hiện tại (sai lệch so với lúc huấn luyện) và Dropout vẫn tắt nơ-ron ngẫu nhiên, khiến dự đoán **không tất định**. Đây là khác biệt hành vi dễ bị bỏ qua nhất khi chuyển code giữa hai framework.

### 5.8. Dữ liệu vào mô hình: chuẩn hóa, dtype và quản lý bộ nhớ

Keras `fit` nhận trực tiếp numpy array (hoặc `tf.data.Dataset`) và tự batching; PyTorch yêu cầu `Dataset`/`DataLoader` và tensor có dtype, shape, phần cứng rõ ràng. Vì vậy các bước tiền xử lý trong PyTorch phải được đặt trong `Dataset` hoặc `transform`:

- **Chuẩn hóa và dtype:** đưa ảnh 0..255 về [0, 1] và dùng `float32` là lựa chọn số học, không phải yêu cầu riêng của framework. Tuy nhiên Keras thường được viết `x.astype("float32") / 255` trước `fit`, còn PyTorch không tự làm; nếu bỏ qua, mô hình vẫn chạy nhưng hội tụ kém và tốn bộ nhớ hơn (float64).
- **Bộ nhớ:** Keras thường nạp toàn bộ mảng vào RAM; PyTorch có thể tạo dữ liệu trong `Dataset.__getitem__`, nên LSTM và object detection chỉ giữ dữ liệu gốc và tạo batch khi cần.
- **Stride:** `torch.as_tensor` không nhận mảng có stride âm (kết quả `np.rot90`, `x[::-1]`); cần `np.ascontiguousarray` trước khi tạo tensor.

Các điểm này giải thích vì sao phần 6 đưa chuẩn hóa, `float32`, dataset lazy và xử lý stride vào phần dữ liệu thay vì coi đó là chi tiết của mô hình.

### 5.9. Tính tái lập và trạng thái ngẫu nhiên

Cả hai framework đều dùng RNG toàn cục, nhưng PyTorch không có một API `fit` bao trùm để đặt seed; người viết phải seed riêng Python, NumPy, torch và CUDA/XPU. `set_seed()` trong helper gom các lời gọi này. Đây là lý do phần 6 đưa `set_seed()` vào helper thay vì chỉ gọi `torch.manual_seed`.

### 5.10. Tổng kết so sánh

Có thể tóm tắt khác biệt theo ba trục:

1. **Mức trừu tượng:** Keras che giấu vòng lặp, phần cứng và chế độ train/eval; PyTorch để người viết xử lý tất cả. Đây là đánh đổi giữa tốc độ viết code và mức kiểm soát.
2. **Cách dựng đồ thị:** Keras dựng đồ thị tĩnh khi gọi lớp; PyTorch dựng động trong `forward`. Điều này ảnh hưởng đến khả năng biểu diễn luồng điều khiển và khả năng export sang runtime suy luận.
3. **Quản lý trạng thái:** Keras gói trạng thái huấn luyện trong `fit`/callback; PyTorch yêu cầu người viết tự quản lý `model.train()`, `model.eval()`, `zero_grad`, `state_dict`. Nhờ vậy PyTorch linh hoạt hơn nhưng cũng dễ sai hơn.

Với mục tiêu của báo cáo — so sánh hai cách triển khai **cùng một mô hình** — việc giữ nguyên siêu tham số và thứ tự bước giúp cô lập ảnh hưởng của framework. Kết quả thực nghiệm (Chương 6) sẽ cho thấy liệu sự khác biệt về mức trừu tượng có dẫn đến khác biệt về độ chính xác, thời gian huấn luyện và tính ổn định hay không.

---

## 6. Các thay đổi khi chuyển sang PyTorch

Mỗi thay đổi dưới đây được giải thích dựa trên khác biệt cơ bản ở mục 5. Xét về phạm vi, các thay đổi thuần túy do framework được trình bày trước; sau đó là các thay đổi liên quan đến chuẩn hóa, bộ nhớ và lỗi dữ liệu, được ghi rõ là lựa chọn triển khai.

### 6.1. Thêm `torch_common.py`

**Thay đổi:** thêm helper gồm `get_device()`, `set_seed()` và `NumpyImageDataset`; không thêm hàm `fit()`.

**Vì sao:**

- Xét về phần cứng, PyTorch không tự đặt mô hình và tensor lên GPU (5.5); do đó, `get_device()` chọn phần cứng theo thứ tự CUDA → Intel XPU(do Pytorch hỗ trợ intel gpu) → CPU.
- Xét về dữ liệu, PyTorch không có lớp tích hợp để đổi NHWC → NCHW và one-hot → chỉ số lớp (5.2, 5.3); vì vậy, phần chuyển đổi được viết một lần trong `NumpyImageDataset`. Việc chuyển đổi này là **bỏ one-hot**, vì `CrossEntropyLoss` nhận label `long` chứ không nhận one-hot.
- Xét về tính tái lập, trạng thái ngẫu nhiên nằm ở các RNG toàn cục (5.9); do đó, `set_seed()` đặt seed cho Python, NumPy, torch và CUDA/XPU.
- Đổi lại, helper không có `fit()`: vòng lặp huấn luyện là phần cần so sánh với Keras (5.4); nếu bao bọc vòng lặp trong helper, phần khác biệt sẽ bị che mất.

**Code:**

```python
def get_device(device=None):
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)
```

```python
class NumpyImageDataset(Dataset):
    def __init__(self, x, y, task="classification", transform=None, normalize=False):
        x = torch.as_tensor(np.ascontiguousarray(np.asarray(x)))
        if x.ndim == 4:
            x = x.permute(0, 3, 1, 2)
        self.x = x.float()
        if normalize:
            self.x = self.x / 255.0

        y = torch.as_tensor(np.ascontiguousarray(np.asarray(y)))
        if task == "classification":
            if y.ndim == 2 and y.size(1) > 1:
                y = y.argmax(1)
            self.y = y.long()
        else:
            self.y = y.float().reshape(-1, 1)
        self.transform = transform
```

### 6.2. Chuyển kiến trúc sang `nn.Module`

**Thay đổi:** mỗi mô hình Keras thành một lớp `nn.Module`, giữ nguyên số lớp, số filter, dropout và kích thước đầu ra; các nhóm lớp lặp lại được gom bằng `nn.Sequential` hoặc hàm nhỏ.

**Vì sao:** Xét về cách dựng đồ thị, Keras Functional API dựng đồ thị tĩnh và tự suy ra kích thước tham số (5.1); ngược lại, PyTorch dựng đồ thị động trong `forward`, đăng ký tham số trong `__init__` và yêu cầu tính thủ công kích thước đầu vào của `nn.Linear`. Hệ quả là việc gom các khối bằng `nn.Sequential` chỉ mang tính trình bày, không phải yêu cầu của framework.

**Code:**

```python
# Keras
inp = Input(shape=(28, 28, 1))
x = Conv2D(64, 3, padding="same", activation="relu")(inp)
x = MaxPooling2D(2)(x)
out = Dense(10, activation="softmax")(Flatten()(x))
model = Model(inp, out)

# PyTorch
class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(64 * 14 * 14, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        return self.fc(torch.flatten(x, 1))
```

### 6.3. Xử lý dữ liệu và label

**Thay đổi:** ảnh chuyển NHWC → NCHW; gender/emotion được chuẩn hóa về [0, 1] và dùng `float32`; label one-hot đổi thành chỉ số lớp; LSTM và object detection dùng dataset tạo dữ liệu khi cần.

**Vì sao:**

- Xét về bố cục dữ liệu, ảnh chuyển từ NHWC sang NCHW (5.2).
- Xét về label, dữ liệu nguồn (gender/emotion) đang ở dạng one-hot do bản Keras dùng `categorical_crossentropy`; PyTorch không cần one-hot, vì `CrossEntropyLoss` nhận logits và label `long` (5.3).
- Xét về tiền xử lý, việc chuẩn hóa, dùng `float32` và dataset lazy là lựa chọn số học và quản lý bộ nhớ (5.8); PyTorch không tự chuyển kiểu hay tự gom lô, trong khi Keras nhận numpy array trực tiếp trong `fit`.

**Code:**

```python
# Nguồn: x_train ở dạng NHWC, y_train ở dạng one-hot (N, C)
train_set = NumpyImageDataset(x_train, y_train, normalize=True)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)

# Bên trong NumpyImageDataset:
#   x: (N, H, W, C) -> (N, C, H, W), float32, chia 255
#   y: (N, C) -> argmax(1) -> (N,), dtype long

criterion = nn.CrossEntropyLoss()
loss = criterion(model(x), y)   # y là chỉ số lớp, không phải one-hot
```

### 6.4. Thay callback bằng code thủ công

**Thay đổi:** `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`, `TensorBoard` được thay bằng `state_dict`, biến `bad_epochs`, scheduler và `SummaryWriter`.

**Vì sao:** Xét về callback, Keras cung cấp hook tại các điểm cố định của `fit` (5.6); ngược lại, PyTorch không có hook cấp vòng lặp, nên các hành vi này phải nằm trong vòng lặp viết tay (5.4). Ngoài ra, `state_dict` chỉ lưu trọng số, không lưu kiến trúc (5.6).

**Code:**

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=5)
writer = SummaryWriter("./logs")

if val_loss < best_loss:
    best_loss = val_loss
    torch.save(model.state_dict(), "best.pt")
    bad_epochs = 0
else:
    bad_epochs += 1

scheduler.step(val_loss)
if bad_epochs >= patience:
    break

# sau khi huấn luyện
model.load_state_dict(torch.load("best.pt", map_location=device))
```

### 6.5. Lỗi và cải thiện hiệu năng khi port

Xét về lỗi và hiệu năng, các thay đổi được tổng hợp trong bảng dưới đây; mỗi mục kèm đoạn Code.

| Thay đổi                                           | Lý do                                                                | Liên hệ                                 |
| ---------------------------------------------------- | --------------------------------------------------------------------- | ----------------------------------------- |
| Gender/emotion chuẩn hóa 0..255 → [0, 1]          | Dữ liệu sai thang và dùng float64 do PyTorch không tự sửa      | 5.8                                       |
| LSTM dùng dataset lazy                              | Tránh cấp phát khoảng 3 GB cho `x_train`                        | 5.8                                       |
| Object detection dùng dataset lazy                  | Tránh nạp 17.760 ảnh vào RAM                                      | 5.8                                       |
| `np.rot90` + `np.ascontiguousarray`              | `torch.as_tensor` không nhận stride âm                           | 5.2                                       |
| Gender `nn.Linear(256 * 2 * 2, 1024)`              | Sau 5 lần pooling còn 2×2; phải tính thủ công                  | 5.1                                       |
| SegNet bỏ `Reshape`/`Permute`/`Softmax`       | `CrossEntropyLoss` nhận logits `(B,7,H,W)` và label `(B,H,W)` | 5.3                                       |
| PIL thay scikit-image                                | Giảm dependency, không cần cài thêm                              | Không thuộc 5 — lựa chọn triển khai |
| SegNet đổi `depth` → `labels` trong tên file | Lỗi tên file dữ liệu, không phải lỗi framework                 | Không thuộc 5 — lỗi dữ liệu         |

**Code:**

```python
# 1) Chuẩn hóa ảnh
self.x = self.x / 255.0

# 2) LSTM: tạo mẫu khi cần, không giữ toàn bộ tensor
def __getitem__(self, i):
    rng = np.random.default_rng(self.seed + i)
    k = int(np.ceil(rng.random() * self.max_len))
    idx = torch.as_tensor(rng.choice(len(self.images), size=k), dtype=torch.long)
    x = torch.zeros(self.max_len, 1, 28, 28)
    x[:k, 0] = self.images[idx].float() / 255.0
    return x, self.targets[idx].sum().float()

# 3) Object detection: đọc ảnh theo lô
def __getitem__(self, i):
    img = Image.open(self.paths[i]).convert("RGB")
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float()
    return x, torch.tensor([self.labels[i]], dtype=torch.float32)

# 4) Stride âm từ np.rot90
x = torch.as_tensor(np.ascontiguousarray(np.asarray(x)))

# 5) Kích thước đầu vào của lớp Linear sau 5 lần pooling
self.fc1 = nn.Linear(256 * 2 * 2, 1024)

# 6) SegNet: logits (B, 7, H, W) và label (B, H, W)
criterion = nn.CrossEntropyLoss()

# 7) Đọc ảnh bằng PIL thay scikit-image
img = Image.open(path).resize((96, 96), Image.BILINEAR)

# 8) Tên file label dùng "labels", không phải "depth"
label_name = p.name.replace("depth", "labels")
```

Hai dòng cuối trong bảng (PIL và tên file label) là lỗi hoặc lựa chọn triển khai, không phải khác biệt bản chất giữa hai framework.

### 6.6. Phần giữ nguyên

**Thay đổi:** giữ nguyên batch size, số epoch, số filter, dropout, learning rate, loại hàm mất mát và thứ tự các mục.

**Vì sao:** Xét về mục tiêu so sánh, việc giữ nguyên cấu hình giúp cô lập ảnh hưởng của framework (5.10). Nếu đổi cả siêu tham số, không thể biết khác biệt về độ chính xác và thời gian là do PyTorch hay do cấu hình mới.

**Code:**

```python
# Giữ nguyên cấu hình của notebook gốc
batch_size = 128
epochs = 30          # emotion: 15; SegNet: 15; object detection: 5
lr = 0.01            # gender/emotion/SegNet dùng Adam với lr = 1e-4
```

Hai notebook `getting_started.ipynb` và `colab_getting_started.ipynb` chỉ kiểm tra môi trường/Colab nên không cần port.

---

## 7. So sánh thay đổi của từng file

11 notebook đã được port. Mỗi mục dưới đây là một file, kèm toàn bộ code của bản Keras/TF cũ và bản PyTorch mới (đã lược các ô `!pip`, `plot_model`/`SVG` và các ô lỗi đã biết).

### 7.1. `0. Getting Started/Iris_Bayesian_decision_making_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
from sklearn import datasets
from sklearn.naive_bayes import GaussianNB

import numpy as np
import time

iris = datasets.load_iris()

# get training and testing indexes randomly
train_indx = np.random.choice(range(0, 150), int(iris.target.shape[0]/100*60), replace=False)
test_indx = np.array([indx for indx in np.arange(0, 150, 1) if indx not in train_indx])

x_train = iris.data[train_indx, :]
y_train = iris.target[train_indx]

x_test = iris.data[test_indx, :]
y_test = iris.target[test_indx]

print(x_train.shape)
print(y_train.shape)
print(x_test.shape)
print(y_test.shape)

mu_0 = np.mean(x_train[y_train == 0], axis=0)
sigma_0 = np.cov(x_train[y_train == 0], rowvar=0)
print(mu_0)
print(sigma_0)

mu_1 = np.mean(x_train[y_train == 1], axis=0)
sigma_1 = np.cov(x_train[y_train == 1], rowvar=0)
print(mu_1)
print(sigma_1)

mu_2 = np.mean(x_train[y_train == 2], axis=0)
sigma_2 = np.cov(x_train[y_train == 2], rowvar=0)
print(mu_2)
print(sigma_2)

gnb = GaussianNB()

y_pred = gnb.fit(x_train, y_train).predict(x_test)
print('Testing classification accuracy: %.4f' % ((y_test == y_pred).sum()/x_test.shape[0]))
```

**Mới (PyTorch):**

```python
import math

import numpy as np
import torch
from sklearn import datasets

np.random.seed(0)
torch.manual_seed(0)
print("torch", torch.__version__)

iris = datasets.load_iris()

X = torch.tensor(iris.data, dtype=torch.float32)
y = torch.tensor(iris.target, dtype=torch.long)

# Same 60/40 random split as the original notebook
train_indx = np.random.choice(range(0, 150), int(iris.target.shape[0] / 100 * 60), replace=False)
test_indx = np.array([i for i in range(150) if i not in train_indx])
train_indx = torch.as_tensor(train_indx, dtype=torch.long)
test_indx = torch.as_tensor(test_indx, dtype=torch.long)

x_train, y_train = X[train_indx], y[train_indx]
x_test, y_test = X[test_indx], y[test_indx]

print("train:", tuple(x_train.shape), "test:", tuple(x_test.shape))

classes = torch.unique(y_train)
n_classes = len(classes)

# scikit-learn adds var_smoothing * max(variance) for numerical stability
epsilon = 1e-9 * x_train.var(dim=0, unbiased=False).max()

means = torch.stack([x_train[y_train == c].mean(dim=0) for c in classes])
vars_ = torch.stack([x_train[y_train == c].var(dim=0, unbiased=False) for c in classes]) + epsilon
priors = torch.stack([(y_train == c).float().mean() for c in classes])

for i, c in enumerate(classes):
    print("class", int(c))
    print("  mean     :", means[i].tolist())
    print("  variance :", vars_[i].tolist())
    print("  prior    :", float(priors[i]))

# Full covariance is printed for comparison with the original np.cov cell.
# Gaussian Naive Bayes uses only the diagonal (the variance above).
for c in classes:
    xc = x_train[y_train == c]
    print("class", int(c), "full covariance:\n", torch.cov(xc.T))

def gaussian_log_likelihood(x, mean, var):
    # log N(x | mean, diag(var)) for every sample
    return -0.5 * (torch.log(2 * math.pi * var) + (x - mean) ** 2 / var).sum(dim=1)

# log P(class) + log P(x | class) for each class
log_joint = torch.stack(
    [gaussian_log_likelihood(x_test, means[i], vars_[i]) + torch.log(priors[i])
     for i in range(n_classes)],
    dim=1)

y_pred = classes[log_joint.argmax(dim=1)]

accuracy = (y_pred == y_test).float().mean().item()
print("Testing classification accuracy: %.4f" % accuracy)
```

**Giải thích:** Gaussian Naive Bayes là mô hình closed-form: không có optimizer, không có epoch. Bản PyTorch ước lượng mean, variance, prior bằng tensor rồi lấy `argmax` của log posterior.

### 7.2. `1. MLP/MNIST_MLP_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
# Demo

from tensorflow import keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import SGD

from IPython.display import SVG

from tensorflow.keras.utils import plot_model

import time
import numpy as np
import matplotlib.pyplot as plt

num_classes = 10   # 10 classes: 0, 1,..., 9

# the data, shuffled and split between train and test sets
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.reshape(60000, 28, 28)
x_test = x_test.reshape(10000, 28, 28)
x_train = x_train.astype('float32')
x_test = x_test.astype('float32')
x_train /= 255
x_test /= 255
print(x_train.shape[0], 'train samples')
print(x_test.shape[0], 'test samples')

# convert class vectors to binary class matrices
y_train = keras.utils.to_categorical(y_train, num_classes)
y_test = keras.utils.to_categorical(y_test, num_classes)

# 28x28 MNIST image
input_image = Input(shape=(28, 28), name='Input')

# matrix ---> vector
x = Flatten(name='flatten')(input_image)

# FC layers + dropout
x = Dense(units=512, activation='relu', name='fc1')(x)
x = Dropout(rate=0.2, name='dropout1')(x)

x = Dense(units=512, activation='relu', name='fc2')(x)
x = Dropout(rate=0.2, name='dropout2')(x)

output_label = Dense(units=num_classes, activation='softmax', name='fc3_10ways_softmax')(x)

# define model
model = Model(inputs=input_image, outputs=output_label, name='mnist_mlp')

# print model summary
model.summary()

# declare learning rate, loss function, and model metric
loss = 'categorical_crossentropy'
lr = 0.01
model.compile(loss=loss, optimizer=SGD(learning_rate=lr), metrics=['accuracy'])

# train the model
batch_size = 128
epochs = 30

starting_time = time.time()
history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    batch_size=batch_size,
                    epochs=epochs)
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))

score = model.evaluate(x_test, y_test)
print('Test loss:', score[0])
print('Test accuracy:', score[1])

# select a test image randomly
random_test_index = np.random.choice(x_test.shape[0], size=1)[0]
test_img = x_test[random_test_index]
test_label = np.argmax(y_test[random_test_index])

# predict test image with trained model
pred_label = model.predict(np.expand_dims(test_img, axis=0))
pred_label = np.argmax(pred_label)

plt.imshow(test_img, cmap='gray')
plt.title('true label = %d, predicted label = %d' % (test_label, pred_label))
plt.show()

random_test_index = np.random.choice(x_test.shape[0], size=1)[0]
test_img = x_test[random_test_index]
test_label = np.argmax(y_test[random_test_index])

plt.imshow(test_img, cmap='gray')

test_label

test_img.shape

model.input_shape, model.output_shape

np.expand_dims(test_img, axis = 0).shape

y_pred = model.predict(np.expand_dims(test_img, axis = 0))

y_pred.shape

np.sum(y_pred, axis = 1)

np.argmax(y_pred, axis = 1)

model1 = Model(inputs = model.input, outputs =  [model.get_layer("fc2").output, model.output])

y_feat, y_pred = model1.predict(np.expand_dims(test_img, axis = 0))

y_feat.shape, y_pred.shape

y_feat
```

**Mới (PyTorch):**

```python
import sys
import pathlib
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.append(str(pathlib.Path.cwd().parents[0]))
from torch_common import get_device, set_seed

set_seed(0)
device = get_device()
print("torch", torch.__version__, "| device", device)

data_root = pathlib.Path.home() / ".cache" / "torchvision"

train_set = datasets.MNIST(data_root, train=True, download=True, transform=transforms.ToTensor())
test_set = datasets.MNIST(data_root, train=False, download=True, transform=transforms.ToTensor())

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128)

print(len(train_set), "train samples")
print(len(test_set), "test samples")

class MNISTMLP(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.drop1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(512, 512)
        self.drop2 = nn.Dropout(0.2)
        self.out = nn.Linear(512, num_classes)

    def forward_features(self, x):
        x = torch.relu(self.fc1(self.flatten(x)))
        x = self.drop1(x)
        x = torch.relu(self.fc2(x))
        return x

    def forward(self, x):
        return self.out(self.drop2(self.forward_features(x)))


model = MNISTMLP().to(device)
print(model)
print("parameters:", sum(p.numel() for p in model.parameters()))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

epochs = 30
starting_time = time.time()
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)

    model.eval()
    correct = total = 0
    val_loss = 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            val_loss += criterion(out, y).item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)

    print(f"epoch {epoch:02d} | loss {train_loss/len(train_set):.4f} "
          f"| val_loss {val_loss/total:.4f} | val_acc {correct/total:.4f}")

print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))

model.eval()
correct = total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)

print("Test accuracy: %.4f" % (correct / total))

import matplotlib.pyplot as plt

idx = torch.randint(0, len(test_set), (1,)).item()
img, label = test_set[idx]          # (1, 28, 28)
model.eval()
with torch.no_grad():
    pred = model(img.unsqueeze(0).to(device)).argmax(1).item()

plt.imshow(img.squeeze(), cmap="gray")
plt.title(f"true label = {label}, predicted label = {pred}")
plt.show()

model.eval()
features, labels = [], []
with torch.no_grad():
    for x, y in test_loader:
        features.append(model.forward_features(x.to(device)).cpu())
        labels.append(y)
features = torch.cat(features).numpy()
labels = torch.cat(labels).numpy()
print(features.shape)

from sklearn.decomposition import PCA

z = PCA(n_components=2).fit_transform(features)
plt.figure(figsize=(7, 7))
plt.scatter(z[:, 0], z[:, 1], c=labels, s=4, cmap="tab10")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("fc2 features of the MNIST test set")
plt.show()
```

**Giải thích:** Bỏ one-hot và softmax; label là `long`, `CrossEntropyLoss` tự áp dụng softmax. Vòng lặp viết tay thay cho `fit`.

### 7.3. `1. MLP/Func_apxm_MLP_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import numpy as np
from scipy.stats import multivariate_normal

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import SGD

import time
from IPython.display import clear_output

# training ------------------------------
A = 32j
x1, x2 = np.mgrid[-3.0:3.0:A, -3.0:3.0:A]
x1x2 = np.column_stack([x1.flat, x2.flat])

mu = np.array([0.0, 0.0])
covariance = np.diag([1, 1])

y = multivariate_normal.pdf(x1x2, mean=mu, cov=covariance)
y = y.reshape(x1.shape)

x_train = x1x2
y_train = y.flatten()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(x1, x2, y)
plt.title('training data')
plt.show()

# testing -------------------------------
A = 10j

x1, x2 = np.mgrid[-3.0:3.0:A, -3.0:3.0:A]
x1x2 = np.column_stack([x1.flat, x2.flat])

mu = np.array([0.0, 0.0])
covariance = np.diag([1, 1])

y = multivariate_normal.pdf(x1x2, mean=mu, cov=covariance)
y = y.reshape(x1.shape)

x_test = x1x2
y_test = y.flatten()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(x1, x2, y)
plt.title('testing data')
plt.show()

def gauss_mlp(B=16):
    # 2 input nodes
    inp = Input(shape=(2,), name='Input')

    # FC layers
    x = Dense(units=B, activation='sigmoid', name='fc')(inp)

    # Output
    gauss_out = Dense(units=1, activation='sigmoid', name='gauss_apxm')(x)

    # define model
    model = Model(inputs=inp, outputs=gauss_out, name='gauss_mlp')

    return model

train_error = []
test_error = []
tot_train = 1001
A_array = []

B = 16
C = 100
for A in np.arange(100, tot_train, 100):
    # define the model
    model = gauss_mlp(B=B)

    # compile the model
    loss = 'mean_squared_error'
    lr = 0.01
    model.compile(loss=loss, optimizer=SGD(learning_rate=lr))

    # train the model
    batch_size = 128
    epochs = C

    # items for training
    sel_indx = np.random.choice(range(1, tot_train), size=A, replace=False)
    model.fit(x_train[sel_indx], y_train[sel_indx],
                        validation_data=(x_test, y_test),
                        batch_size=batch_size,
                        epochs=epochs,
                        verbose=0)

    train_error.append(model.evaluate(x_train, y_train, verbose=0))
    test_error.append(model.evaluate(x_test, y_test, verbose=0))
    A_array.append(A)

    # plot the relationship between A (training samples) and loss
    clear_output()
    plt.plot(A_array, train_error, label='training')
    plt.plot(A_array, test_error, label='testing')
    plt.legend()
    plt.title('Number of training samples (A)')
    plt.xlabel('#-samples')
    plt.ylabel('Error')
    plt.show()

train_error = []
test_error = []
B_array = []
tot_train = 1001

A = 800
B = 8
C = 100
while B <= 512:
    # define the model
    model = gauss_mlp(B=B)

    # compile the model
    loss = 'mean_squared_error'
    lr = 0.01
    model.compile(loss=loss, optimizer=SGD(learning_rate=lr))

    # train the model
    batch_size = 128
    epochs = C

    # items for training
    sel_indx = np.random.choice(range(1, tot_train), size=A, replace=False)
    model.fit(x_train[sel_indx], y_train[sel_indx],
                        validation_data=(x_test, y_test),
                        batch_size=batch_size,
                        epochs=epochs,
                        verbose=0)

    train_error.append(model.evaluate(x_train, y_train, verbose=0))
    test_error.append(model.evaluate(x_test, y_test, verbose=0))
    B_array.append(B)

    # plot the relationship between B (hidden nodes) and loss
    clear_output()
    plt.plot(B_array, train_error, label='training')
    plt.plot(B_array, test_error, label='testing')
    plt.legend()
    plt.title('Number of hidden nodes (B)')
    plt.xlabel('Number of hidden nodes')
    plt.ylabel('Error')
    plt.show()

    B *= 2

train_error = []
test_error = []
tot_train = 1001
C_array = []

A = 800
B = 128
for C in np.arange(10, 200, 10):
    # define the model
    model = gauss_mlp(B=B)

    # compile the model
    loss = 'mean_squared_error'
    lr = 0.01
    model.compile(loss=loss, optimizer=SGD(learning_rate=lr))

    # train the model
    batch_size = 128
    epochs = C

    # items for training
    sel_indx = np.random.choice(range(1, tot_train), size=A, replace=False)
    model.fit(x_train[sel_indx], y_train[sel_indx],
                        validation_data=(x_test, y_test),
                        batch_size=batch_size,
                        epochs=epochs,
                        verbose=0)

    train_error.append(model.evaluate(x_train, y_train, verbose=0))
    test_error.append(model.evaluate(x_test, y_test, verbose=0))
    C_array.append(C)

    # plot the relationship between C (epochs) and loss
    clear_output()
    plt.plot(C_array, train_error, label='training')
    plt.plot(C_array, test_error, label='testing')
    plt.legend()
    plt.title('Number of epochs (C)')
    plt.xlabel('Epochs')
    plt.ylabel('Error')
    plt.show()
```

**Mới (PyTorch):**

```python
import sys
import pathlib

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt

sys.path.append(str(pathlib.Path.cwd().parents[0]))
from torch_common import set_seed

set_seed(0)

def make_grid(n):
    x1, x2 = np.mgrid[-3.0:3.0:complex(n), -3.0:3.0:complex(n)]
    points = np.column_stack([x1.flat, x2.flat]).astype("float32")
    pdf = multivariate_normal.pdf(points, mean=[0.0, 0.0], cov=np.diag([1, 1])).astype("float32")
    return torch.from_numpy(points), torch.from_numpy(pdf.reshape(-1, 1))


x_train, y_train = make_grid(32)   # 32 x 32 = 1024 points
x_test, y_test = make_grid(10)     # 10 x 10 = 100 points

x1, x2 = np.mgrid[-3.0:3.0:32j, -3.0:3.0:32j]
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(x1, x2, y_train.reshape(32, 32).numpy())
plt.title("training data")
plt.show()

print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)

class GaussMLP(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.fc = nn.Linear(2, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        x = torch.sigmoid(self.fc(x))
        return torch.sigmoid(self.out(x))


print(GaussMLP())

def train_model(A=800, B=16, C=100, batch_size=128, seed=0):
    set_seed(seed)
    model = GaussMLP(B)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    idx = torch.randperm(len(x_train))[:A]
    loader = DataLoader(TensorDataset(x_train[idx], y_train[idx]),
                        batch_size=batch_size, shuffle=True)

    for _ in range(C):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        train_loss = criterion(model(x_train), y_train).item()
        test_loss = criterion(model(x_test), y_test).item()
    return model, train_loss, test_loss

A_values, train_error, test_error = [], [], []
for A in range(100, 1001, 100):
    _, tr, te = train_model(A=A, B=16, C=100)
    A_values.append(A)
    train_error.append(tr)
    test_error.append(te)

plt.plot(A_values, train_error, label="training")
plt.plot(A_values, test_error, label="testing")
plt.legend()
plt.title("Number of training samples (A)")
plt.xlabel("#-samples")
plt.ylabel("Error")
plt.show()

B_values, train_error, test_error = [], [], []
B = 8
while B <= 512:
    _, tr, te = train_model(A=800, B=B, C=100)
    B_values.append(B)
    train_error.append(tr)
    test_error.append(te)
    B *= 2

plt.plot(B_values, train_error, label="training")
plt.plot(B_values, test_error, label="testing")
plt.legend()
plt.title("Number of hidden nodes (B)")
plt.xlabel("Number of hidden nodes")
plt.ylabel("Error")
plt.show()

C_values, train_error, test_error = [], [], []
for C in range(10, 200, 10):
    _, tr, te = train_model(A=800, B=128, C=C)
    C_values.append(C)
    train_error.append(tr)
    test_error.append(te)

plt.plot(C_values, train_error, label="training")
plt.plot(C_values, test_error, label="testing")
plt.legend()
plt.title("Number of epochs (C)")
plt.xlabel("Epochs")
plt.ylabel("Error")
plt.show()
```

**Giải thích:** Mỗi lần chạy tạo mô hình mới; `torch.randperm` lấy mẫu từ toàn bộ 1024 điểm (bản Keras chỉ lấy 1000 điểm).

### 7.4. `2. CNN + MLP/1_MNIST_CNN_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
# Demo

from tensorflow import keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import SGD

from IPython.display import SVG
from tensorflow.keras.utils import plot_model

import time
import numpy as np
import matplotlib.pyplot as plt

num_classes = 10   # 10 classes: 0, 1,..., 9

# the data, shuffled and split between train and test sets
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.reshape(60000, 28, 28, 1)
x_test = x_test.reshape(10000, 28, 28, 1)
x_train = x_train.astype('float32')
x_test = x_test.astype('float32')
x_train /= 255
x_test /= 255
print(x_train.shape[0], 'train samples')
print(x_test.shape[0], 'test samples')

# convert class vectors to binary class matrices
y_train = keras.utils.to_categorical(y_train, num_classes)
y_test = keras.utils.to_categorical(y_test, num_classes)

#   [0, 1, 2]
# 0  1  0  0
# 1  0  1  0
# 2  0  0  1
keras.utils.to_categorical(2, num_classes = 3)

# 28x28 MNIST image
input_image = Input(shape=(28, 28, 1), name='Input')

# conv, pooling layers + dropout
x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', name='conv1')(input_image)
x = MaxPooling2D(pool_size=(2, 2), name='pool1')(x)
x = Dropout(rate=0.2, name='conv_dropout1')(x)

x = Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu', name='conv2')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool2')(x)
x = Dropout(rate=0.2, name='conv_dropout2')(x)

x = Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu', name='conv3')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool3')(x)
x = Dropout(rate=0.2, name='conv_dropout3')(x)

# similar to the MLP example!
# matrix ---> vector
x = Flatten(name='flatten')(x)

# FC layers + dropout
x = Dense(units=512, activation='relu', name='fc1')(x)
x = Dropout(rate=0.2, name='fc_dropout1')(x)

x = Dense(units=512, activation='relu', name='fc2')(x)
x = Dropout(rate=0.2, name='fc_dropout2')(x)

output_label = Dense(units=num_classes, activation='softmax', name='fc3_10ways_softmax')(x)

# define model
model = Model(inputs=input_image, outputs=output_label, name='mnist_mlp')

# print model summary
model.summary()

# declare learning rate, loss function, and model metric
loss = 'categorical_crossentropy'
lr = 0.01
model.compile(loss=loss, optimizer=SGD(learning_rate=lr), metrics=['accuracy'])

# train the model
batch_size = 128
epochs = 30

starting_time = time.time()
history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    batch_size=batch_size,
                    epochs=epochs)
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))

score = model.evaluate(x_test, y_test)
print('Test loss:', score[0])
print('Test accuracy:', score[1])

x_train.shape, y_train.shape, np.argmax(y_train, axis = 1).shape

data_org = x_train.reshape(x_train.shape[0], -1)
data_lbl = np.argmax(y_train, axis = 1)
print(data_org.shape, data_lbl.shape)

from sklearn.decomposition import PCA
pca = PCA(n_components=2)
org_pca = pca.fit_transform(data_org)

print(org_pca.shape)

import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(8, 8))
sns.scatterplot(x=org_pca[:, 0], y=org_pca[:, 1], hue=data_lbl, palette='viridis')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Visualization of MNIST dataset using PCA', {'fontsize': 15})

# select a test image randomly
random_test_index = np.random.choice(x_test.shape[0], size=1)[0]
test_img = x_test[random_test_index]
test_label = np.argmax(y_test[random_test_index])

# predict test image with trained model
pred_label = model.predict(np.expand_dims(test_img, axis=0))
pred_label = np.argmax(pred_label)

plt.imshow(test_img[:, :, 0], cmap='gray')
plt.title('true label = %d, predicted label = %d' % (test_label, pred_label))
plt.show()

model_fc2 = Model(inputs = model.input, outputs = model.get_layer("fc2").output)

y_feat = model_fc2.predict(x_train)

print(y_feat.shape)

from sklearn.decomposition import PCA
pca_fc2 = PCA(n_components=2)
fc2_pca = pca_fc2.fit_transform(y_feat)

print(fc2_pca.shape)

import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(8, 8))
sns.scatterplot(x=fc2_pca[:, 0], y=fc2_pca[:, 1], hue=data_lbl, palette='viridis')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Visualization of MNIST dataset using PCA', {'fontsize': 15})

from tensorflow.keras.layers import GlobalAveragePooling2D

x1 = model.get_layer("pool3").output
x1 = GlobalAveragePooling2D()(x1)

model2 = Model(inputs = model.input, outputs = x1)

y2_feat = model2.predict(x_train)

print(y2_feat.shape)

from sklearn.decomposition import PCA
pca_y2 = PCA(n_components=2)
y2_pca = pca_y2.fit_transform(y2_feat)

import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(8, 8))
sns.scatterplot(x=y2_pca[:, 0], y=y2_pca[:, 1], hue=data_lbl, palette='viridis')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Visualization of MNIST dataset using PCA', {'fontsize': 15})
```

**Mới (PyTorch):**

```python
import sys
import pathlib
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.append(str(pathlib.Path.cwd().parents[0]))
from torch_common import get_device, set_seed

set_seed(0)
device = get_device()
print("torch", torch.__version__, "| device", device)

data_root = pathlib.Path.home() / ".cache" / "torchvision"

train_set = datasets.MNIST(data_root, train=True, download=True, transform=transforms.ToTensor())
test_set = datasets.MNIST(data_root, train=False, download=True, transform=transforms.ToTensor())

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128)

print(len(train_set), "train samples")
print(len(test_set), "test samples")

class MNISTCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(0.2)
        self.fc1 = nn.Linear(256 * 3 * 3, 512)
        self.fc2 = nn.Linear(512, 512)
        self.out = nn.Linear(512, num_classes)

    def features(self, x):
        x = self.drop(self.pool(torch.relu(self.conv1(x))))
        x = self.drop(self.pool(torch.relu(self.conv2(x))))
        return self.drop(self.pool(torch.relu(self.conv3(x))))

    def forward_features(self, x):
        x = torch.flatten(self.features(x), 1)
        x = self.drop(torch.relu(self.fc1(x)))
        return torch.relu(self.fc2(x))

    def forward_gap(self, x):
        x = torch.nn.functional.adaptive_avg_pool2d(self.features(x), 1)
        return torch.flatten(x, 1)

    def forward(self, x):
        return self.out(self.drop(self.forward_features(x)))


model = MNISTCNN().to(device)
print(model)
print("parameters:", sum(p.numel() for p in model.parameters()))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

epochs = 30
starting_time = time.time()
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)

    model.eval()
    correct = total = 0
    val_loss = 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            val_loss += criterion(out, y).item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)

    print(f"epoch {epoch:02d} | loss {train_loss/len(train_set):.4f} "
          f"| val_loss {val_loss/total:.4f} | val_acc {correct/total:.4f}")

print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))

model.eval()
correct = total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)

print("Test accuracy: %.4f" % (correct / total))

from sklearn.decomposition import PCA

model.eval()
fc2_features, gap_features, labels = [], [], []
with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        fc2_features.append(model.forward_features(x).cpu())
        gap_features.append(model.forward_gap(x).cpu())
        labels.append(y)

fc2_features = torch.cat(fc2_features).numpy()
gap_features = torch.cat(gap_features).numpy()
labels = torch.cat(labels).numpy()
print(fc2_features.shape, gap_features.shape)

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, feat, title in [(axes[0], fc2_features, "fc2"),
                        (axes[1], gap_features, "pool3 + GAP")]:
    z = PCA(n_components=2).fit_transform(feat)
    ax.scatter(z[:, 0], z[:, 1], c=labels, s=2, cmap="tab10")
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
plt.show()
```

**Giải thích:** `forward_features()` thay cho `get_layer("fc2").output`; `forward_gap()` thay cho `pool3` + `GlobalAveragePooling2D`. PCA vẫn dùng đặc trưng `fc2` và `pool3`.

### 7.5. `2. CNN + MLP/2_Human_Gender_CNN_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
# Demo

import keras
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.optimizers import Adam

from IPython.display import SVG
from tensorflow.keras.utils import model_to_dot

import time
import numpy as np
import matplotlib.pyplot as plt

num_classes = 2   # male vs. female

x_train = np.load('64_64_11938_4098_train_x_onehot.npy')
y_train = np.load('64_64_11938_4098_train_y_onehot.npy')
x_train = np.rot90(x_train, k=3, axes=(1, 2))

x_test = np.load('64_64_5968_4098_val_x_onehot.npy')
y_test = np.load('64_64_5968_4098_val_y_onehot.npy')
x_test = np.rot90(x_test, k=3, axes=(1, 2))

# 64x64 portray image
input_image = Input(shape=(64, 64, 1), name='Input')

# conv, pooling layers + dropout
x = Conv2D(filters=16, kernel_size=(3, 3), padding='same', activation='relu', name='conv1_1')(input_image)
x = Conv2D(filters=16, kernel_size=(3, 3), padding='same', activation='relu', name='conv1_2')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool1')(x)
x = Dropout(rate=0.2, name='conv_dropout1')(x)

x = Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu', name='conv2_1')(x)
x = Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu', name='conv2_2')(x)
x = Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu', name='conv2_3')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool2')(x)
x = Dropout(rate=0.2, name='conv_dropout2')(x)

x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', name='conv3_1')(x)
x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', name='conv3_2')(x)
x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', name='conv3_3')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool3')(x)
x = Dropout(rate=0.2, name='conv_dropout3')(x)

x = Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu', name='conv4_1')(x)
x = Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu', name='conv4_2')(x)
x = Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu', name='conv4_3')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool4')(x)
x = Dropout(rate=0.2, name='conv_dropout4')(x)

x = Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu', name='conv5_1')(x)
x = Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu', name='conv5_2')(x)
x = Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu', name='conv5_3')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool5')(x)
x = Dropout(rate=0.2, name='conv_dropout5')(x)

# similar to the MLP example!
# matrix ---> vector
x = Flatten(name='flatten')(x)

# FC layers + dropout
x = Dense(units=1024, activation='relu', name='fc1')(x)
x = Dropout(rate=0.2, name='fc_dropout1')(x)

x = Dense(units=1024, activation='relu', name='fc2')(x)
x = Dropout(rate=0.2, name='fc_dropout2')(x)

output_label = Dense(units=num_classes, activation='softmax', name='fc3_10ways_softmax')(x)

# define model
model = Model(inputs=input_image, outputs=output_label, name='mnist_mlp')

# print model summary
model.summary()

# declare learning rate, loss function, and model metric
loss = 'categorical_crossentropy'
lr = 0.0001
model.compile(loss=loss, optimizer=Adam(learning_rate=lr), metrics=['accuracy'])

# train the model
batch_size = 128
epochs = 30

starting_time = time.time()
history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    batch_size=batch_size,
                    epochs=epochs)
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))

score = model.evaluate(x_test, y_test)
print('Test loss:', score[0])
print('Test accuracy:', score[1])

def int2gender(num):
    if num == 0:
        return 'female'
    else:
        return 'male'

# select a test image randomly
random_test_index = np.random.choice(x_test.shape[0], size=1)[0]
test_img = x_test[random_test_index]
test_label = np.argmax(y_test[random_test_index])

# predict test image with trained model
pred_label = model.predict(np.expand_dims(test_img, axis=0))
pred_label = np.argmax(pred_label)

plt.imshow(test_img[:, :, 0], cmap='gray')
plt.title('true label = %s, predicted label = %s' % (int2gender(test_label), int2gender(pred_label)))
plt.show()
```

**Mới (PyTorch):**

```python
import sys
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(str(pathlib.Path.cwd().parents[0]))
from torch_common import get_device, set_seed, NumpyImageDataset

set_seed(0)
device = get_device()
print("torch", torch.__version__, "| device", device)

x_train = np.load('64_64_11938_4098_train_x_onehot.npy')
y_train = np.load('64_64_11938_4098_train_y_onehot.npy')
x_train = np.rot90(x_train, k=3, axes=(1, 2))

x_test = np.load('64_64_5968_4098_val_x_onehot.npy')
y_test = np.load('64_64_5968_4098_val_y_onehot.npy')
x_test = np.rot90(x_test, k=3, axes=(1, 2))

# NHWC -> NCHW, one-hot -> class index, 0..255 -> 0..1
train_set = NumpyImageDataset(x_train, y_train, normalize=True)
test_set = NumpyImageDataset(x_test, y_test, normalize=True)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128)

print(train_set.x.shape, test_set.x.shape)

def conv_block(cin, cout, n):
    layers = []
    for _ in range(n):
        layers += [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True)]
        cin = cout
    layers += [nn.MaxPool2d(2), nn.Dropout(0.2)]
    return nn.Sequential(*layers)


class GenderCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16, 2),
            conv_block(16, 32, 3),
            conv_block(32, 64, 3),
            conv_block(64, 128, 3),
            conv_block(128, 256, 3),
        )
        self.fc1 = nn.Linear(256 * 2 * 2, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = torch.flatten(self.features(x), 1)
        x = self.drop(torch.relu(self.fc1(x)))
        x = self.drop(torch.relu(self.fc2(x)))
        return self.out(x)


model = GenderCNN().to(device)
print(model)
print("parameters:", sum(p.numel() for p in model.parameters()))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

epochs = 30
starting_time = time.time()
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)

    model.eval()
    correct = total = 0
    val_loss = 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            val_loss += criterion(out, y).item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)

    print(f"epoch {epoch:02d} | loss {train_loss/len(train_set):.4f} "
          f"| val_loss {val_loss/total:.4f} | val_acc {correct/total:.4f}")

print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))

model.eval()
correct = total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)

print("Test accuracy: %.4f" % (correct / total))

import matplotlib.pyplot as plt

def int2gender(num):
    return "female" if num == 0 else "male"

idx = torch.randint(0, len(test_set), (1,)).item()
img, label = test_set[idx]
model.eval()
with torch.no_grad():
    pred = model(img.unsqueeze(0).to(device)).argmax(1).item()

plt.imshow(img.squeeze(), cmap="gray")
plt.title(f"true = {int2gender(label)}, pred = {int2gender(pred)}")
plt.show()
```

**Giải thích:** `NumpyImageDataset` đổi NHWC → NCHW, one-hot → chỉ số lớp, 0..255 → [0, 1], và xử lý stride âm của `np.rot90`. Sau 5 lần pooling, đặc trưng là 256×2×2 nên `nn.Linear(256 * 2 * 2, 1024)`.

### 7.6. `2. CNN + MLP/3_Emotion_Reg_CNN_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
# Demo

import keras
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.optimizers import Adam

from IPython.display import SVG
from tensorflow.keras.utils import model_to_dot

import time
import numpy as np
import matplotlib.pyplot as plt

num_classes = 7   # angry, disgust, fear, happy, neutral, sad, and surprise

trainingset = np.loadtxt('fer2013_training_onehot.csv', delimiter=',')
testingset = np.loadtxt('fer2013_publictest_onehot.csv', delimiter=',')

trainingset

n_inputs = 2304
n_classes = 7
img_dim = 48

x_training = trainingset[:, 0:n_inputs]
y_training = trainingset[:, n_inputs:n_inputs + n_classes]

x_testing = testingset[:, 0:n_inputs]
y_testing = testingset[:, n_inputs:n_inputs + n_classes]

x_training = x_training.reshape(x_training.shape[0], 48, 48)
# x_training = np.expand_dims(x_training, axis=3)

x_testing = x_testing.reshape(x_testing.shape[0], 48, 48)
# x_testing = np.expand_dims(x_testing, axis=3)

# 64x64 portray image
input_image = Input(shape=(48, 48, 1), name='Input')

# conv, pooling layers + dropout
x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', name='conv1_1')(input_image)
x = Conv2D(filters=64, kernel_size=(3, 3), padding='valid', activation='relu', name='conv1_2')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool1')(x)
x = Dropout(rate=0.25, name='conv_dropout1')(x)

x = Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu', name='conv2_1')(x)
x = Conv2D(filters=128, kernel_size=(3, 3), padding='valid', activation='relu', name='conv2_2')(x)
x = Conv2D(filters=218, kernel_size=(3, 3), padding='same', activation='relu', name='conv2_3')(x)
x = Conv2D(filters=218, kernel_size=(3, 3), padding='valid', activation='relu', name='conv2_4')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool2')(x)
x = Dropout(rate=0.25, name='conv_dropout2')(x)

# similar to the MLP example!
# matrix ---> vector
x = Flatten(name='flatten')(x)

# FC layers + dropout
x = Dense(units=1024, activation='relu', name='fc1')(x)
x = Dropout(rate=0.5, name='fc_dropout1')(x)

output_label = Dense(units=num_classes, activation='softmax', name='fc3_7ways_softmax')(x)

# define model
model = Model(inputs=input_image, outputs=output_label, name='emo_cnn')

# print model summary
model.summary()

# declare learning rate, loss function, and model metric
loss = 'categorical_crossentropy'
lr = 0.0001
model.compile(loss=loss, optimizer=Adam(learning_rate=lr), metrics=['accuracy'])

# train the model
batch_size = 128
epochs = 15

starting_time = time.time()
history = model.fit(x_training, y_training,
                    validation_data=(x_testing, y_testing),
                    batch_size=batch_size,
                    epochs=epochs)
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))

score = model.evaluate(x_testing, y_testing)
print('Test loss:', score[0])
print('Test accuracy:', score[1])

def get_emotion(ohv):
    indx = np.argmax(ohv)
  
    if indx == 0:
        return 'angry'
    elif indx == 1:
        return 'disgust'
    elif indx == 2:
        return 'fear'
    elif indx == 3:
        return 'happy'
    elif indx == 4:
        return 'sad'
    elif indx == 5:
        return 'surprise'
    elif indx == 6:
        return 'neutral'

# 2163
img_indx = np.uint32(np.random.rand()*(testingset.shape[0] - 1))
sample = x_testing[img_indx, :]
sample = sample.reshape(48, 48)

pred_cls = model.predict(sample.reshape(1, 48, 48, 1))

plt.imshow(sample, cmap='gray')
plt.show()
print('> testing image index: %d\n> true emotion: %s\n> predicted emotion: %s' % (img_indx, get_emotion(y_testing[img_indx, :]), get_emotion(pred_cls)))
```

**Mới (PyTorch):**

```python
import sys
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(str(pathlib.Path.cwd().parents[0]))
from torch_common import get_device, set_seed, NumpyImageDataset

set_seed(0)
device = get_device()
print("torch", torch.__version__, "| device", device)

trainingset = np.loadtxt('fer2013_training_onehot.csv', delimiter=',')
testingset = np.loadtxt('fer2013_publictest_onehot.csv', delimiter=',')

n_inputs, n_classes = 2304, 7
x_training = trainingset[:, :n_inputs].reshape(-1, 48, 48)
y_training = trainingset[:, n_inputs:n_inputs + n_classes]

x_testing = testingset[:, :n_inputs].reshape(-1, 48, 48)
y_testing = testingset[:, n_inputs:n_inputs + n_classes]

# NHWC -> NCHW, one-hot -> class index, 0..255 -> 0..1
train_set = NumpyImageDataset(x_training, y_training, normalize=True)
test_set = NumpyImageDataset(x_testing, y_testing, normalize=True)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128)

print(train_set.x.shape, test_set.x.shape)

class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3)
        self.conv5 = nn.Conv2d(128, 218, 3, padding=1)
        self.conv6 = nn.Conv2d(218, 218, 3)
        self.pool = nn.MaxPool2d(2)
        self.drop1 = nn.Dropout(0.25)
        self.drop2 = nn.Dropout(0.25)
        self.drop3 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(218 * 9 * 9, 1024)
        self.out = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.drop1(self.pool(torch.relu(self.conv2(x))))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))
        x = torch.relu(self.conv5(x))
        x = self.drop2(self.pool(torch.relu(self.conv6(x))))
        x = torch.flatten(x, 1)
        x = self.drop3(torch.relu(self.fc1(x)))
        return self.out(x)


model = EmotionCNN().to(device)
print(model)
print("parameters:", sum(p.numel() for p in model.parameters()))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

epochs = 15
starting_time = time.time()
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)

    model.eval()
    correct = total = 0
    val_loss = 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            val_loss += criterion(out, y).item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)

    print(f"epoch {epoch:02d} | loss {train_loss/len(train_set):.4f} "
          f"| val_loss {val_loss/total:.4f} | val_acc {correct/total:.4f}")

print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))

model.eval()
correct = total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)

print("Test accuracy: %.4f" % (correct / total))

import matplotlib.pyplot as plt

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

idx = torch.randint(0, len(test_set), (1,)).item()
img, label = test_set[idx]
model.eval()
with torch.no_grad():
    pred = model(img.unsqueeze(0).to(device)).argmax(1).item()

plt.imshow(img.squeeze(), cmap="gray")
plt.title(f"true = {EMOTIONS[label]}, pred = {EMOTIONS[pred]}")
plt.show()
```

**Giải thích:** Dữ liệu được thêm chiều kênh, chuẩn hóa và đổi label one-hot thành chỉ số lớp. Lớp `fc1` nhận `218 * 9 * 9 = 17.658` đặc trưng.

### 7.7. `3. CNN + LSTM/MNIST_CNN_LSTM_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
# Demo

import keras
from keras.datasets import mnist
from keras.models import Model
from keras.layers import Input, TimeDistributed, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, LSTM
from keras.optimizers import SGD

from IPython.display import SVG
from tensorflow.keras.utils import model_to_dot

import time
import numpy as np
import matplotlib.pyplot as plt

# the data, shuffled and split between train and test sets
(X_train_raw, y_train_temp), (X_test_raw, y_test_temp) = mnist.load_data()

#basic image processing
X_train_raw = X_train_raw.astype('float32')
X_test_raw  = X_test_raw.astype('float32')
X_train_raw /= 255
X_test_raw  /= 255

print('X_train_raw shape:', X_train_raw.shape)
print(X_train_raw.shape[0], 'train samples')
print(X_test_raw.shape[0], 'test samples')

n_train = X_train_raw.shape[0]
x_train = []
y_train = []

n_test = X_test_raw.shape[0]
x_test = []
y_test = []

np.random.seed(2018)
maxToAdd = 8
size = 28

x_train = np.zeros((n_train, maxToAdd, size, size, 1))

for i in range(0, n_train):
    #initialize a training example of max_num_time_steps, im_size, im_size
    output = np.zeros((maxToAdd, size, size, 1))
    #decide how many MNIST images to put in that tensor
    numToAdd = int(np.ceil(np.random.rand()*maxToAdd))
    #sample that many images
    indices = np.random.choice(X_train_raw.shape[0], size=numToAdd)
    example = X_train_raw[indices]
    #sum up the outputs for new output
    exampleY = y_train_temp[indices]
    output[0:numToAdd,:,:,0] = example
    x_train[i, :, :, :, :] = output
    y_train.append(np.sum(exampleY))

y_train = np.array(y_train)

print("x_train shape: ", x_train.shape)
print("y_train shape: ", y_train.shape)

# Test the model
x_test = np.zeros((n_test, maxToAdd, size, size, 1))
for i in range(0, n_test):
    output = np.zeros((maxToAdd, size, size, 1))
    numToAdd = int(np.ceil(np.random.rand()*maxToAdd))
    indices = np.random.choice(X_test_raw.shape[0], size=numToAdd)
    example = X_test_raw[indices]
    exampleY = y_test_temp[indices]
    output[0:numToAdd,:,:,0] = example
    x_test[i, :, :, :, :] = output
    y_test.append(np.sum(exampleY))

x_test = np.array(x_test)
y_test = np.array(y_test)

print("x_test shape: ", x_test.shape)
print("y_test shape: ", y_test.shape)

# 28x28 MNIST image
input_image = Input(shape=(maxToAdd, 28, 28, 1), name='Input')

# conv, pooling layers + dropout
x = TimeDistributed(Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu'), name='conv1')(input_image)
x = TimeDistributed(MaxPooling2D(pool_size=(2, 2)), name='pool1')(x)
x = TimeDistributed(Dropout(rate=0.2), name='conv_dropout1')(x)

x = TimeDistributed(Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu'), name='conv2')(x)
x = TimeDistributed(MaxPooling2D(pool_size=(2, 2)), name='pool2')(x)
x = TimeDistributed(Dropout(rate=0.2), name='conv_dropout2')(x)

x = TimeDistributed(Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu'), name='conv3')(x)
x = TimeDistributed(MaxPooling2D(pool_size=(2, 2)), name='pool3')(x)
x = TimeDistributed(Dropout(rate=0.2), name='conv_dropout3')(x)

# similar to the MLP example!
# matrix ---> vector
x = TimeDistributed(Flatten(), name='flatten')(x)

# LSTM + dropout
x = LSTM(units=128, return_sequences=True, name='lstm1')(x)
x = LSTM(units=128, return_sequences=False, name='lstm2')(x)
x = Dropout(rate=0.22, name='lstm_dropout')(x)

output_label = Dense(units=1, name='fc3_10ways_softmax')(x)

# define model
model = Model(inputs=input_image, outputs=output_label, name='mnist_mlp')

# print model summary
model.summary()

# declare learning rate, loss function, and model metric
loss = 'mean_absolute_error'
lr = 0.01
model.compile(loss=loss, optimizer=SGD(learning_rate=lr))

# train the model
batch_size = 128
epochs = 30

starting_time = time.time()
history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    batch_size=batch_size,
                    epochs=epochs)
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))

score = model.evaluate(x_test, y_test)
print('Mean absolute error of testing set:', score)

# select a test image randomly
random_test_index = np.random.choice(x_test.shape[0], size=1)[0]

plt.figure(figsize=(10, 5))
for indx in range(maxToAdd):
    plt.subplot(1, maxToAdd, indx + 1)
    test_img = x_test[random_test_index, indx, :, :, 0]
    plt.axis('off')
    plt.imshow(test_img, cmap='gray')

# estimate summation of testing images
est_sum = model.predict(np.expand_dims(x_test[random_test_index], axis=0))[0][0]

print('> actual summation = %d' % y_test[random_test_index])
print('> estimated summation = %.3f' % est_sum)
plt.show()
```

**Mới (PyTorch):**

```python
import sys
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

sys.path.append(str(pathlib.Path.cwd().parents[0]))
from torch_common import get_device, set_seed

set_seed(0)
device = get_device()
print("torch", torch.__version__, "| device", device)

data_root = pathlib.Path.home() / ".cache" / "torchvision"
train_raw = datasets.MNIST(data_root, train=True, download=True)
test_raw = datasets.MNIST(data_root, train=False, download=True)

train_images = train_raw.data          # uint8 (60000, 28, 28)
train_targets = train_raw.targets      # list[int]
test_images = test_raw.data
test_targets = test_raw.targets


class SumMNIST(Dataset):
    def __init__(self, images, targets, length, max_len=8, seed=0):
        self.images = images
        self.targets = torch.as_tensor(targets, dtype=torch.long)
        self.length = length
        self.max_len = max_len
        self.seed = seed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed + i)
        k = int(np.ceil(rng.random() * self.max_len))
        idx = torch.as_tensor(rng.choice(len(self.images), size=k), dtype=torch.long)
        x = torch.zeros(self.max_len, 1, 28, 28)
        x[:k, 0] = self.images[idx].float() / 255.0
        y = self.targets[idx].sum().float()
        return x, y


train_set = SumMNIST(train_images, train_targets, length=60000, seed=0)
test_set = SumMNIST(test_images, test_targets, length=10000, seed=100000)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128)

xb, yb = next(iter(train_loader))
print(xb.shape, yb.shape, yb[:8])

class CNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Flatten(),
        )
        self.lstm1 = nn.LSTM(256 * 3 * 3, 128, batch_first=True)
        self.lstm2 = nn.LSTM(128, 128, batch_first=True)
        self.drop = nn.Dropout(0.22)
        self.out = nn.Linear(128, 1)

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = self.conv(x.reshape(b * t, c, h, w)).reshape(b, t, -1)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        return self.out(self.drop(x[:, -1]))


model = CNNLSTM().to(device)
print(model)
print("parameters:", sum(p.numel() for p in model.parameters()))

criterion = nn.L1Loss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

epochs = 30
starting_time = time.time()
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y.unsqueeze(1))
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)

    model.eval()
    val_loss = 0.0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            val_loss += criterion(model(x), y.unsqueeze(1)).item() * x.size(0)
            total += x.size(0)

    print(f"epoch {epoch:02d} | loss {train_loss/len(train_set):.4f} "
          f"| val_mae {val_loss/total:.4f}")

print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))

model.eval()
val_loss = 0.0
total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        val_loss += criterion(model(x), y.unsqueeze(1)).item() * x.size(0)
        total += x.size(0)

print("Mean absolute error: %.4f" % (val_loss / total))

import matplotlib.pyplot as plt

idx = torch.randint(0, len(test_set), (1,)).item()
x, y = test_set[idx]
model.eval()
with torch.no_grad():
    pred = model(x.unsqueeze(0).to(device)).item()

plt.figure(figsize=(12, 2))
for i in range(8):
    plt.subplot(1, 8, i + 1)
    plt.imshow(x[i, 0], cmap="gray")
    plt.axis("off")
plt.suptitle(f"true sum = {y.item():.0f}, predicted = {pred:.3f}")
plt.show()
```

**Giải thích:** `TimeDistributed` được thay bằng reshape `(B,T,C,H,W)` → `(B*T,C,H,W)` rồi đưa về `(B,T,đặc_trưng)` cho LSTM. `SumMNIST` tạo mẫu trong `__getitem__`, tránh cấp phát khoảng 3 GB.

### 7.8. `4. Training Utilities/2_Human_Gender_CNN_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
# Demo

import keras
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.optimizers import Adam

# Training utilities
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard

from IPython.display import SVG
from tensorflow.keras.utils import model_to_dot

import time
import numpy as np
import matplotlib.pyplot as plt

num_classes = 2   # male vs. female

x_train = np.load('64_64_11938_4098_train_x_onehot.npy')
y_train = np.load('64_64_11938_4098_train_y_onehot.npy')
x_train = np.rot90(x_train, k=3, axes=(1, 2))

x_test = np.load('64_64_5968_4098_val_x_onehot.npy')
y_test = np.load('64_64_5968_4098_val_y_onehot.npy')
x_test = np.rot90(x_test, k=3, axes=(1, 2))

# 64x64 portray image
input_image = Input(shape=(64, 64, 1), name='Input')

# conv, pooling layers + dropout
x = Conv2D(filters=16, kernel_size=(3, 3), padding='same', activation='relu', name='conv1_1')(input_image)
x = Conv2D(filters=16, kernel_size=(3, 3), padding='same', activation='relu', name='conv1_2')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool1')(x)
x = Dropout(rate=0.2, name='conv_dropout1')(x)

x = Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu', name='conv2_1')(x)
x = Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu', name='conv2_2')(x)
x = Conv2D(filters=32, kernel_size=(3, 3), padding='same', activation='relu', name='conv2_3')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool2')(x)
x = Dropout(rate=0.2, name='conv_dropout2')(x)

x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', name='conv3_1')(x)
x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', name='conv3_2')(x)
x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', name='conv3_3')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool3')(x)
x = Dropout(rate=0.2, name='conv_dropout3')(x)

x = Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu', name='conv4_1')(x)
x = Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu', name='conv4_2')(x)
x = Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu', name='conv4_3')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool4')(x)
x = Dropout(rate=0.2, name='conv_dropout4')(x)

x = Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu', name='conv5_1')(x)
x = Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu', name='conv5_2')(x)
x = Conv2D(filters=256, kernel_size=(3, 3), padding='same', activation='relu', name='conv5_3')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool5')(x)
x = Dropout(rate=0.2, name='conv_dropout5')(x)

# similar to the MLP example!
# matrix ---> vector
x = Flatten(name='flatten')(x)

# FC layers + dropout
x = Dense(units=1024, activation='relu', name='fc1')(x)
x = Dropout(rate=0.2, name='fc_dropout1')(x)

x = Dense(units=1024, activation='relu', name='fc2')(x)
x = Dropout(rate=0.2, name='fc_dropout2')(x)

output_label = Dense(units=num_classes, activation='softmax', name='fc3_10ways_softmax')(x)

# define model
model = Model(inputs=input_image, outputs=output_label, name='mnist_mlp')

# print model summary
model.summary()

# declare learning rate, loss function, and model metric
loss = 'categorical_crossentropy'
lr = 0.001
model.compile(loss=loss, optimizer=Adam(learning_rate=lr), metrics=['accuracy'])

# train the model
batch_size = 128
epochs = 100000 # Since we are going to use EarlyStopping, the number of epochs should be as large as possible!

# ===============================
#      Training utilities
# ===============================
# ModelCheckpoint: save model while training
check_pointer = ModelCheckpoint(monitor='val_loss', save_best_only=True, filepath='best.keras')

# EarlyStopping: stop training early to avoid overfitting
early_stopping_after_epochs = 5
early_stopping = EarlyStopping(monitor='val_loss', patience=early_stopping_after_epochs)

# ReduceLROnPlateau: reduce learning rate while training (new_lr = lr x factor)
reduce_lr_after_epochs = 5
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=reduce_lr_after_epochs, min_lr=0.0001)

# TensorBoard: plot training and validation metrics
tf_board = TensorBoard(log_dir='./logs')
# Open cmd, run tensorboard --logdir=./logs then follow the instruction

starting_time = time.time()
model.fit(x_train, y_train,
          validation_data=(x_test, y_test),
          batch_size=batch_size,
          epochs=epochs,
          callbacks=[check_pointer, early_stopping, reduce_lr, tf_board])

print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))

model.load_weights('best.keras')
model.evaluate(x_test, y_test)

cp = plt.imread('checkpoints.PNG')
plt.figure(figsize=(15, 10))
plt.imshow(cp)
plt.show()

cp = plt.imread('tfboard.PNG')
plt.figure(figsize=(16, 13))
plt.imshow(cp)
plt.show()

score = model.evaluate(x_test, y_test)
print('Test loss:', score[0])
print('Test accuracy:', score[1])

def int2gender(num):
    if num == 0:
        return 'female'
    else:
        return 'male'

# select a test image randomly
random_test_index = np.random.choice(x_test.shape[0], size=1)[0]
test_img = x_test[random_test_index]
test_label = np.argmax(y_test[random_test_index])

# predict test image with trained model
pred_label = model.predict(np.expand_dims(test_img, axis=0))
pred_label = np.argmax(pred_label)

plt.imshow(test_img[:, :, 0], cmap='gray')
plt.title('true label = %s, predicted label = %s' % (int2gender(test_label), int2gender(pred_label)))
plt.show()
```

**Mới (PyTorch):**

```python
import copy
import sys
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.append(str(pathlib.Path.cwd().parents[0]))
from torch_common import get_device, set_seed, NumpyImageDataset

set_seed(0)
device = get_device()
print("torch", torch.__version__, "| device", device)

x_train = np.load('64_64_11938_4098_train_x_onehot.npy')
y_train = np.load('64_64_11938_4098_train_y_onehot.npy')
x_train = np.rot90(x_train, k=3, axes=(1, 2))

x_test = np.load('64_64_5968_4098_val_x_onehot.npy')
y_test = np.load('64_64_5968_4098_val_y_onehot.npy')
x_test = np.rot90(x_test, k=3, axes=(1, 2))

train_set = NumpyImageDataset(x_train, y_train, normalize=True)
test_set = NumpyImageDataset(x_test, y_test, normalize=True)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128)

def conv_block(cin, cout, n):
    layers = []
    for _ in range(n):
        layers += [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True)]
        cin = cout
    layers += [nn.MaxPool2d(2), nn.Dropout(0.2)]
    return nn.Sequential(*layers)


class GenderCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16, 2),
            conv_block(16, 32, 3),
            conv_block(32, 64, 3),
            conv_block(64, 128, 3),
            conv_block(128, 256, 3),
        )
        self.fc1 = nn.Linear(256 * 2 * 2, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = torch.flatten(self.features(x), 1)
        x = self.drop(torch.relu(self.fc1(x)))
        x = self.drop(torch.relu(self.fc2(x)))
        return self.out(x)


model = GenderCNN().to(device)
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.1, patience=5, min_lr=1e-4)
writer = SummaryWriter("./logs/gender")

patience = 5
best_loss = float("inf")
bad_epochs = 0
best_state = None
max_epochs = 100000

starting_time = time.time()
for epoch in range(1, max_epochs + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)

    model.eval()
    correct = total = 0
    val_loss = 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            val_loss += criterion(out, y).item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    val_loss /= total
    val_acc = correct / total

    writer.add_scalar("loss/train", train_loss / len(train_set), epoch)
    writer.add_scalar("loss/val", val_loss, epoch)
    writer.add_scalar("acc/val", val_acc, epoch)
    scheduler.step(val_loss)

    if val_loss < best_loss:
        best_loss = val_loss
        bad_epochs = 0
        best_state = copy.deepcopy(model.state_dict())
        torch.save(best_state, "best.pt")
        flag = "saved"
    else:
        bad_epochs += 1
        flag = ""

    print(f"epoch {epoch:03d} | loss {train_loss/len(train_set):.4f} "
          f"| val_loss {val_loss:.4f} | val_acc {val_acc:.4f} {flag}")

    if bad_epochs >= patience:
        print(f"early stop at epoch {epoch}")
        break

writer.close()
print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))

model.load_state_dict(torch.load("best.pt", map_location=device))
model.eval()

correct = total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)

print("Test accuracy: %.4f" % (correct / total))
```

**Giải thích:** Bốn callback được thay bằng code trong vòng lặp. Trọng số tốt nhất lưu bằng `state_dict`; TensorBoard dùng `SummaryWriter`.

### 7.9. `4. Training Utilities/3_Emotion_Reg_CNN_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
# Demo

import keras
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.optimizers import Adam
import tensorflow as tf
from keras.callbacks import EarlyStopping

from IPython.display import SVG
from tensorflow.keras.utils import model_to_dot

import time
import numpy as np
import matplotlib.pyplot as plt

num_classes = 7   # angry, disgust, fear, happy, neutral, sad, and surprise

trainingset = np.loadtxt('fer2013_training_onehot.csv', delimiter=',')
testingset = np.loadtxt('fer2013_publictest_onehot.csv', delimiter=',')

trainingset

n_inputs = 2304
n_classes = 7
img_dim = 48

x_training = trainingset[:, 0:n_inputs]
y_training = trainingset[:, n_inputs:n_inputs + n_classes]

x_testing = testingset[:, 0:n_inputs]
y_testing = testingset[:, n_inputs:n_inputs + n_classes]

x_training = x_training.reshape(x_training.shape[0], 48, 48)
x_training = np.expand_dims(x_training, axis=3)

x_testing = x_testing.reshape(x_testing.shape[0], 48, 48)
x_testing = np.expand_dims(x_testing, axis=3)

# 64x64 portray image
input_image = Input(shape=(48, 48, 1), name='Input')

# conv, pooling layers + dropout
x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', name='conv1_1')(input_image)
x = Conv2D(filters=64, kernel_size=(3, 3), padding='valid', activation='relu', name='conv1_2')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool1')(x)
x = Dropout(rate=0.25, name='conv_dropout1')(x)

x = Conv2D(filters=128, kernel_size=(3, 3), padding='same', activation='relu', name='conv2_1')(x)
x = Conv2D(filters=128, kernel_size=(3, 3), padding='valid', activation='relu', name='conv2_2')(x)
x = Conv2D(filters=218, kernel_size=(3, 3), padding='same', activation='relu', name='conv2_3')(x)
x = Conv2D(filters=218, kernel_size=(3, 3), padding='valid', activation='relu', name='conv2_4')(x)
x = MaxPooling2D(pool_size=(2, 2), name='pool2')(x)
x = Dropout(rate=0.25, name='conv_dropout2')(x)

# similar to the MLP example!
# matrix ---> vector
x = Flatten(name='flatten')(x)

# FC layers + dropout
x = Dense(units=1024, activation='relu', name='fc1')(x)
x = Dropout(rate=0.5, name='fc_dropout1')(x)

output_label = Dense(units=num_classes, activation='softmax', name='fc3_7ways_softmax')(x)

# define model
model = Model(inputs=input_image, outputs=output_label, name='emo_cnn')

# print model summary
model.summary()

# Data augmentation, applied on the fly by Keras preprocessing layers
data_augmentation = keras.Sequential([
    keras.layers.RandomRotation(0.125),  # 45 degrees
    keras.layers.RandomTranslation(0.2, 0.2),
    keras.layers.RandomFlip('horizontal')])

def augment(x, y):
    return data_augmentation(x, training=True), y

# declare learning rate, loss function, and model metric
loss = 'categorical_crossentropy'
lr = 0.0001
model.compile(loss=loss, optimizer=Adam(learning_rate=lr), metrics=['accuracy'])

# EarlyStopping: stop training early to avoid overfitting
early_stopping_after_epochs = 5
early_stopping = EarlyStopping(monitor='val_loss', patience=early_stopping_after_epochs)

# train the model
batch_size = 128
epochs = 100

starting_time = time.time()
train_ds = tf.data.Dataset.from_tensor_slices((x_training, y_training))
train_ds = train_ds.shuffle(1000).batch(batch_size)
train_ds = train_ds.map(augment)

history = model.fit(train_ds,
                    validation_data=(x_testing, y_testing),
                    epochs=epochs,
                    callbacks=[early_stopping])
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))

score = model.evaluate(x_testing, y_testing)
print('Test loss:', score[0])
print('Test accuracy:', score[1])

def get_emotion(ohv):
    indx = np.argmax(ohv)
  
    if indx == 0:
        return 'angry'
    elif indx == 1:
        return 'disgust'
    elif indx == 2:
        return 'fear'
    elif indx == 3:
        return 'happy'
    elif indx == 4:
        return 'sad'
    elif indx == 5:
        return 'surprise'
    elif indx == 6:
        return 'neutral'

# 2163
img_indx = np.uint32(np.random.rand()*(testingset.shape[0] - 1))
sample = x_testing[img_indx, :]
sample = sample.reshape(48, 48)

pred_cls = model.predict(sample.reshape(1, 48, 48, 1))

plt.imshow(sample, cmap='gray')
plt.show()
print('> testing image index: %d\n> true emotion: %s\n> predicted emotion: %s' % (img_indx, get_emotion(y_testing[img_indx, :]), get_emotion(pred_cls)))
```

**Mới (PyTorch):**

```python
import sys
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.append(str(pathlib.Path.cwd().parents[0]))
from torch_common import get_device, set_seed, NumpyImageDataset

set_seed(0)
device = get_device()
print("torch", torch.__version__, "| device", device)

trainingset = np.loadtxt('fer2013_training_onehot.csv', delimiter=',')
testingset = np.loadtxt('fer2013_publictest_onehot.csv', delimiter=',')

n_inputs, n_classes = 2304, 7
x_training = trainingset[:, :n_inputs].reshape(-1, 48, 48)
y_training = trainingset[:, n_inputs:n_inputs + n_classes]
x_testing = testingset[:, :n_inputs].reshape(-1, 48, 48)
y_testing = testingset[:, n_inputs:n_inputs + n_classes]

# Keras RandomRotation(0.125) = 45 degrees
train_tf = transforms.Compose([
    transforms.RandomRotation(45),
    transforms.RandomAffine(degrees=0, translate=(0.2, 0.2)),
    transforms.RandomHorizontalFlip(),
])

train_set = NumpyImageDataset(x_training, y_training, normalize=True, transform=train_tf)
test_set = NumpyImageDataset(x_testing, y_testing, normalize=True)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128)
print(train_set.x.shape, test_set.x.shape)

class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3)
        self.conv5 = nn.Conv2d(128, 218, 3, padding=1)
        self.conv6 = nn.Conv2d(218, 218, 3)
        self.pool = nn.MaxPool2d(2)
        self.drop1 = nn.Dropout(0.25)
        self.drop2 = nn.Dropout(0.25)
        self.drop3 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(218 * 9 * 9, 1024)
        self.out = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.drop1(self.pool(torch.relu(self.conv2(x))))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))
        x = torch.relu(self.conv5(x))
        x = self.drop2(self.pool(torch.relu(self.conv6(x))))
        x = torch.flatten(x, 1)
        x = self.drop3(torch.relu(self.fc1(x)))
        return self.out(x)


model = EmotionCNN().to(device)
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

patience = 5
best_loss = float("inf")
bad_epochs = 0
best_state = None
max_epochs = 100

starting_time = time.time()
for epoch in range(1, max_epochs + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)

    model.eval()
    correct = total = 0
    val_loss = 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            val_loss += criterion(out, y).item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    val_loss /= total
    val_acc = correct / total

    if val_loss < best_loss:
        best_loss = val_loss
        bad_epochs = 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad_epochs += 1

    print(f"epoch {epoch:03d} | loss {train_loss/len(train_set):.4f} "
          f"| val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")

    if bad_epochs >= patience:
        print(f"early stop at epoch {epoch}")
        break

if best_state is not None:
    model.load_state_dict(best_state)
print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))

model.eval()
correct = total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)

print("Test accuracy: %.4f" % (correct / total))
```

**Giải thích:** Keras dùng hệ số `0.125` (phần của 360°), PyTorch dùng độ. Augmentation chỉ áp dụng cho tập train; tập validation không có transform.

### 7.10. `5. Others/1_segnet_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
# Demo
# based on https://github.com/imlab-uiip/keras-segnet

from keras import models
from keras.layers import Conv2D, BatchNormalization, Activation, MaxPooling2D, UpSampling2D, Reshape, Permute
from keras.optimizers import Adam

import os, time, numpy as np, matplotlib.pyplot as plt
from skimage.io import imread
from skimage.transform import resize

n_classes = 7
kernel = 3
img_h = img_w = 96

def prepare_segnet_data(root_path):
    loi = os.listdir(root_path)

    data_x = np.zeros((int(len(loi)), img_h, img_w, 1))
    data_y = np.zeros((int(len(loi)), img_h, img_w, n_classes), dtype=np.uint8)

    for im_ind, fn in enumerate(loi):
        def gray2classes(label_img, img_h=96, img_w=96, n_classes=7):
            label_img_oh = np.zeros((img_h, img_w, n_classes), dtype=np.uint8)

            def get_oh(label_img, class_color):
                oh_tmp = np.zeros((img_h, img_w), dtype=np.uint8)
                oh_tmp[np.where(label_img == class_color)] = 1
                return oh_tmp

            # palm
            class_color = 255
            class_indx = 0
            label_img_oh[:, :, class_indx] = get_oh(label_img, class_color)

            # finger 1
            class_color = 43
            class_indx = 1
            label_img_oh[:, :, class_indx] = get_oh(label_img, class_color)

            # finger 2
            class_color = 85
            class_indx = 2
            label_img_oh[:, :, class_indx] = get_oh(label_img, class_color)

            # finger 3
            class_color = 128
            class_indx = 3
            label_img_oh[:, :, class_indx] = get_oh(label_img, class_color)

            # finger 4
            class_color = 170
            class_indx = 4
            label_img_oh[:, :, class_indx] = get_oh(label_img, class_color)

            # finger 5
            class_color = 212
            class_indx = 5
            label_img_oh[:, :, class_indx] = get_oh(label_img, class_color)

            # background
            class_color = 0
            class_indx = 6
            label_img_oh[:, :, class_indx] = get_oh(label_img, class_color)

            return label_img_oh

        fn = os.path.join(root_path, fn)
        labels_fn = fn.replace('depth', 'labels')

        img = np.uint8(resize(imread(fn), (img_h, img_w), order=0, mode='constant', preserve_range=True))
        img = np.expand_dims(img, axis=2)

        label = gray2classes(np.uint8(resize(imread(labels_fn), (img_h, img_w), order=0, mode='constant', preserve_range=True)), img_h=img_h, img_w=img_w, n_classes=n_classes)

        data_x[im_ind, :, :, :] = img
        data_y[im_ind, :, :, :] = label

    data_y = data_y.reshape((int(len(loi)), img_h * img_w, n_classes))

    return data_x, data_y

root_path = './data/segnet/train/depth'
x_train, y_train = prepare_segnet_data(root_path)

root_path = './data/segnet/test/depth'
x_test, y_test = prepare_segnet_data(root_path)

plt.imshow(x_test[1000, :, :, 0], cmap='gray')
plt.show()

plt.figure(figsize=(18, 5))
fin_ind = 1
plt.subplot(1, 7, fin_ind)
plt.imshow(y_test[1000, :, fin_ind - 1].reshape(img_h, img_w), cmap='gray')
fin_ind = 2
plt.subplot(1, 7, fin_ind)
plt.imshow(y_test[1000, :, fin_ind - 1].reshape(img_h, img_w), cmap='gray')
fin_ind = 3
plt.subplot(1, 7, fin_ind)
plt.imshow(y_test[1000, :, fin_ind - 1].reshape(img_h, img_w), cmap='gray')
fin_ind = 4
plt.subplot(1, 7, fin_ind)
plt.imshow(y_test[1000, :, fin_ind - 1].reshape(img_h, img_w), cmap='gray')
fin_ind = 5
plt.subplot(1, 7, fin_ind)
plt.imshow(y_test[1000, :, fin_ind - 1].reshape(img_h, img_w), cmap='gray')
fin_ind = 6
plt.subplot(1, 7, fin_ind)
plt.imshow(y_test[1000, :, fin_ind - 1].reshape(img_h, img_w), cmap='gray')
fin_ind = 7
plt.subplot(1, 7, fin_ind)
plt.imshow(y_test[1000, :, fin_ind - 1].reshape(img_h, img_w), cmap='gray')
plt.show()

encoding_layers = [
    Conv2D(64, (kernel, kernel), padding='same', input_shape=(img_h, img_w, 1)),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(64, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(),

    Conv2D(128, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(128, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(),

    Conv2D(256, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(256, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(256, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(),

    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(),

    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(),
]

autoencoder = models.Sequential()
autoencoder.encoding_layers = encoding_layers

for l in autoencoder.encoding_layers:
    autoencoder.add(l)

decoding_layers = [
    UpSampling2D(),
    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),

    UpSampling2D(),
    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(512, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(256, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),

    UpSampling2D(),
    Conv2D(256, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(256, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(128, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),

    UpSampling2D(),
    Conv2D(128, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(64, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),

    UpSampling2D(),
    Conv2D(64, (kernel, kernel), padding='same'),
    BatchNormalization(),
    Activation('relu'),
    Conv2D(n_classes, (1, 1), padding='valid'),
    BatchNormalization(),
]
autoencoder.decoding_layers = decoding_layers
for l in autoencoder.decoding_layers:
    autoencoder.add(l)

autoencoder.add(Reshape((n_classes, img_h * img_w)))
autoencoder.add(Permute((2, 1)))
autoencoder.add(Activation('softmax'))

autoencoder.summary()

lr = 0.0001
batch_size = 8
nb_epoch = 15

optimizer = Adam(learning_rate=lr)
autoencoder.compile(loss="categorical_crossentropy", optimizer=optimizer, metrics=['accuracy'])

start_time = time.time()

autoencoder.fit(x_train, y_train,
                validation_data=(x_test, y_test),
                batch_size=batch_size, epochs=nb_epoch,
                verbose=1)

training_time = time.time() - start_time
print('> training time: ' + str(training_time) + 's')

score = autoencoder.evaluate(x_test, y_test)
print('Test loss:', score[0])
print('Test accuracy:', score[1])

def class_to_rgb(output_dis):
    rgb_out = np.ones((img_h, img_w, 3), dtype=float)

    rgb_out[np.where(output_dis == 0)] = [0, 0, 0]
    rgb_out[np.where(output_dis == 1)] = [0, 0, 0.5]
    rgb_out[np.where(output_dis == 2)] = [0, 0.5, 0]
    rgb_out[np.where(output_dis == 3)] = [0.5, 0, 0]
    rgb_out[np.where(output_dis == 4)] = [0.5, 0, 0.5]
    rgb_out[np.where(output_dis == 5)] = [0.5, 0.5, 0]
    rgb_out[np.where(output_dis == 6)] = [1, 1, 1]

    return rgb_out

plt.subplot(1, 2, 1)
ran_ind = np.random.choice(range(int(x_test.shape[0])), 1)[0]
plt.imshow(x_test[ran_ind, :, :, 0], cmap='gray')

plt.subplot(1, 2, 2)
segnet_out = autoencoder.predict(np.expand_dims(np.expand_dims(x_test[ran_ind, :, :, 0], axis=0), axis=3))
segnet_rgb = class_to_rgb(np.argmax(segnet_out.reshape(96, 96, 7), axis=2))
plt.imshow(segnet_rgb)

plt.show()
```

**Mới (PyTorch):**

```python
import sys
import pathlib
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image

sys.path.append(str(pathlib.Path.cwd().parents[0]))
from torch_common import get_device, set_seed

set_seed(0)
device = get_device()
print("torch", torch.__version__, "| device", device)

if not pathlib.Path("data/segnet").exists():
    with zipfile.ZipFile("depth_hand.zip") as z:
        z.extractall(".")

print(sorted(pathlib.Path("data/segnet/train/depth").glob("*.png"))[:2])
print(len(list(pathlib.Path("data/segnet/train/depth").glob("*.png"))), "train images")
print(len(list(pathlib.Path("data/segnet/test/depth").glob("*.png"))), "test images")

IMG_SIZE = 96
COLOR_TO_CLASS = {255: 0, 43: 1, 85: 2, 128: 3, 170: 4, 212: 5, 0: 6}
LUT = np.zeros(256, dtype=np.uint8)
for color, cls in COLOR_TO_CLASS.items():
    LUT[color] = cls


def load_gray(path):
    img = Image.open(path).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def load_label(path):
    img = Image.open(path).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    return LUT[np.asarray(img, dtype=np.uint8)]


def prepare(root):
    root = pathlib.Path(root)
    xs, ys = [], []
    for p in sorted((root / "depth").glob("*.png")):
        xs.append(torch.from_numpy(load_gray(p)).unsqueeze(0))
        label_name = p.name.replace("depth", "labels")
        ys.append(torch.from_numpy(load_label(root / "labels" / label_name)).long())
    return torch.stack(xs), torch.stack(ys)


x_train, y_train = prepare("data/segnet/train")
x_test, y_test = prepare("data/segnet/test")
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)

train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=8, shuffle=True)
test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=8)

def conv_bn(cin, cout, k=3, pad=1):
    return [nn.Conv2d(cin, cout, k, padding=pad, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True)]


def up():
    return nn.Upsample(scale_factor=2, mode="nearest")


class SegNet(nn.Module):
    def __init__(self, n_classes=7):
        super().__init__()
        self.enc1 = nn.Sequential(*conv_bn(1, 64), *conv_bn(64, 64), nn.MaxPool2d(2))
        self.enc2 = nn.Sequential(*conv_bn(64, 128), *conv_bn(128, 128), nn.MaxPool2d(2))
        self.enc3 = nn.Sequential(*conv_bn(128, 256), *conv_bn(256, 256), *conv_bn(256, 256), nn.MaxPool2d(2))
        self.enc4 = nn.Sequential(*conv_bn(256, 512), *conv_bn(512, 512), *conv_bn(512, 512), nn.MaxPool2d(2))
        self.enc5 = nn.Sequential(*conv_bn(512, 512), *conv_bn(512, 512), *conv_bn(512, 512), nn.MaxPool2d(2))

        self.dec5 = nn.Sequential(up(), *conv_bn(512, 512), *conv_bn(512, 512), *conv_bn(512, 512))
        self.dec4 = nn.Sequential(up(), *conv_bn(512, 512), *conv_bn(512, 512), *conv_bn(512, 256))
        self.dec3 = nn.Sequential(up(), *conv_bn(256, 256), *conv_bn(256, 256), *conv_bn(256, 128))
        self.dec2 = nn.Sequential(up(), *conv_bn(128, 128), *conv_bn(128, 64))
        self.dec1 = nn.Sequential(up(), *conv_bn(64, 64), nn.Conv2d(64, n_classes, 1))

    def forward(self, x):
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)
        x = self.enc4(x)
        x = self.enc5(x)
        x = self.dec5(x)
        x = self.dec4(x)
        x = self.dec3(x)
        x = self.dec2(x)
        return self.dec1(x)


model = SegNet().to(device)
print(model)
print("parameters:", sum(p.numel() for p in model.parameters()))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

epochs = 15
starting_time = time.time()
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()

    print(f"epoch {epoch:02d} | loss {train_loss/len(x_train):.4f} "
          f"| pixel_acc {correct/total:.4f}")

print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))

model.eval()
correct = total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()

print("Test pixel accuracy: %.4f" % (correct / total))

import matplotlib.pyplot as plt

COLORS = np.array([
    [0, 0, 0], [0, 0, 128], [0, 128, 0], [128, 0, 0],
    [128, 0, 128], [128, 128, 0], [255, 255, 255]], dtype=np.uint8)

idx = torch.randint(0, len(x_test), (1,)).item()
with torch.no_grad():
    pred = model(x_test[idx].unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()

plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.imshow(x_test[idx, 0], cmap="gray")
plt.title("depth")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(COLORS[pred])
plt.title("predicted classes")
plt.axis("off")
plt.show()
```

**Giải thích:** Bỏ `Reshape`, `Permute`, `Softmax`; `CrossEntropyLoss` nhận logits `(B,7,H,W)` và label `(B,H,W)`. label màu được đổi sang chỉ số lớp bằng bảng tra 256 phần tử. Dùng PIL thay scikit-image và sửa tên file `depth` → `labels`.

### 7.11. `5. Others/2_obj_detection_pytorch.ipynb`

**Cũ (Keras/TF):**

```python
# Demo
# based on https://github.com/HTuennermann/Vehicle-Detection-and-Tracking

import glob 
from skimage.io import imread
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pylab as plt

from keras.models import Sequential
from keras.layers import Dense, Dropout, Activation, Flatten,Lambda
from keras.layers import Conv2D, MaxPooling2D
from keras import backend as K

cars = glob.glob("./data/obj_detection/vehicles/*/*.png")
non_cars = glob.glob("./data/obj_detection/non-vehicles/*/*.png")

Y = np.concatenate([np.ones(len(cars)), np.zeros(len(non_cars)) - 1])
X = []
for name in cars:  
    X.append(imread(name))
for name in non_cars:  
    X.append(imread(name))
X = np.array(X)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.30)

X_train = X_train.astype('float32')
X_test = X_test.astype('float32')
print('X_train shape:', X_train.shape)
print(X_train.shape[0], 'train samples')
print(X_test.shape[0], 'test samples')

def get_conv(input_shape=(64, 64, 3), filename=None):
    model = Sequential()
    model.add(Lambda(lambda x: x/127.5 - 1., input_shape=input_shape, output_shape=input_shape))
    model.add(Conv2D(10, (3, 3), activation='relu', name='conv1', input_shape=input_shape, padding="same"))
    model.add(Conv2D(10, (3, 3), activation='relu', name='conv2', padding="same"))
    model.add(MaxPooling2D(pool_size=(8, 8)))
    model.add(Dropout(0.25))
    model.add(Conv2D(128, (8, 8), activation="relu", name="dense1"))
    model.add(Dropout(0.5))
    model.add(Conv2D(1, (1,1), name="dense2", activation="tanh"))
    if filename:
        model.load_weights(filename)  
    return model

model = get_conv()
model.add(Flatten())

model.summary()

model.compile(loss='mse', optimizer='adam', metrics=['accuracy'])

model.fit(X_train, Y_train, batch_size=128, epochs=5, verbose=1, validation_data=(X_test, Y_test))
score = model.evaluate(X_test, Y_test, verbose=0)
print('Test score:', score[0])
print('Test accuracy:', score[1])
model.save_weights("localize.weights.h5")

heatmodel = get_conv(input_shape=(None, None, 3), filename="localize.weights.h5")

def locate():
    data = imread("test.jpg")
  
    heatmap = heatmodel.predict(data.reshape(1, data.shape[0], data.shape[1], data.shape[2]))
    sel_heatmap = heatmap[0, :, :, 0] > 0.99

    xx, yy = np.meshgrid(np.arange(heatmap.shape[2]), np.arange(heatmap.shape[1]))
    x = (xx[heatmap[0, :, :, 0] > 0.99])
    y = (yy[heatmap[0, :, :, 0] > 0.99])
  
    for i, j in zip(x, y):
        data[j*8:j*8+64, i*8] = (0, 255, 0)
        data[j*8:j*8+64, i*8+64] = (0, 255, 0)
  
        data[j*8, i*8:i*8+64] = (0, 255, 0)
        data[j*8+64, i*8:i*8+64] = (0, 255, 0)
    return heatmap[0, :, :, 0], sel_heatmap, data

hm, sel_hm, annotated = locate()

plt.figure(figsize=(10, 20))

plt.subplot(3, 1, 1)
plt.title("Heatmap")
plt.imshow(hm)

plt.subplot(3, 1, 2)
plt.title("Car Area")
plt.imshow(sel_hm)

plt.subplot(3, 1, 3)
plt.title("Detected Cars")
plt.imshow(annotated)
plt.show()
```

**Mới (PyTorch):**

```python
import glob
import sys
import pathlib
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.model_selection import train_test_split

sys.path.append(str(pathlib.Path.cwd().parents[0]))
from torch_common import get_device, set_seed

set_seed(0)
device = get_device()
print("torch", torch.__version__, "| device", device)

if not pathlib.Path("data/obj_detection").exists():
    with zipfile.ZipFile("car_data.zip") as z:
        z.extractall(".")

cars = sorted(glob.glob("./data/obj_detection/vehicles/*/*.png"))
non_cars = sorted(glob.glob("./data/obj_detection/non-vehicles/*/*.png"))

paths = cars + non_cars
labels = [1.0] * len(cars) + [-1.0] * len(non_cars)
print(len(cars), "cars +", len(non_cars), "non-cars")

train_paths, test_paths, train_labels, test_labels = train_test_split(
    paths, labels, test_size=0.30, random_state=0)

class CarDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float()
        y = torch.tensor([self.labels[i]], dtype=torch.float32)
        return x, y


train_set = CarDataset(train_paths, train_labels)
test_set = CarDataset(test_paths, test_labels)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128)

class CarNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 10, 3, padding=1)
        self.conv2 = nn.Conv2d(10, 10, 3, padding=1)
        self.pool = nn.MaxPool2d(8)
        self.drop1 = nn.Dropout(0.25)
        self.conv3 = nn.Conv2d(10, 128, 8)
        self.drop2 = nn.Dropout(0.5)
        self.conv4 = nn.Conv2d(128, 1, 1)

    def forward(self, x):
        x = x / 127.5 - 1.0
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.drop1(self.pool(x))
        x = torch.relu(self.conv3(x))
        x = self.drop2(x)
        return torch.tanh(self.conv4(x))


model = CarNet().to(device)
print(model)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters())

epochs = 5
starting_time = time.time()
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x).flatten(1), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)

    model.eval()
    val_loss = 0.0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            val_loss += criterion(model(x).flatten(1), y).item() * x.size(0)
            total += x.size(0)

    print(f"epoch {epoch:02d} | loss {train_loss/len(train_set):.4f} "
          f"| val_mse {val_loss/total:.4f}")

torch.save(model.state_dict(), "localize.pt")
print('> training time is %.4f minutes' % ((time.time() - starting_time) / 60))

import matplotlib.pyplot as plt

model.load_state_dict(torch.load("localize.pt", map_location=device))
model.eval()

img = Image.open("test.jpg").convert("RGB")
orig = np.array(img)
x = torch.from_numpy(orig).permute(2, 0, 1).float().unsqueeze(0).to(device)

with torch.no_grad():
    heat = model(x)[0, 0].cpu().numpy()

sel = heat > 0.99
ys, xs = np.where(sel)
print("heatmap", heat.shape, "boxes", len(xs))

plt.figure(figsize=(10, 8))
plt.imshow(orig)
ax = plt.gca()
for y, x in zip(ys, xs):
    ax.add_patch(plt.Rectangle((x * 8, y * 8), 64, 64, fill=False, edgecolor="lime", linewidth=2))
plt.axis("off")
plt.show()
```

**Giải thích:** Dữ liệu được đọc theo lô thay vì nạp 17.760 ảnh vào RAM; phép chuẩn hóa `x/127.5 - 1` nằm trong `forward` thay cho lớp `Lambda`; đầu ra `(B,1,1,1)` được `flatten(1)` thành `(B,1)` cho `MSELoss`. Trọng số lưu bằng `state_dict` (`localize.pt`).
