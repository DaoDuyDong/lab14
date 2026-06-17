import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Tải dữ liệu CIFAR-10
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Chuẩn hóa ảnh về khoảng [0,1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Xây dựng mô hình MLP
model = keras.Sequential([
    layers.Flatten(input_shape=(32, 32, 3)),
    layers.Dense(512, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(10, activation="softmax")
])

# Biên dịch mô hình
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Huấn luyện
history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1
)

# Đánh giá trên tập test
test_loss, test_acc = model.evaluate(x_test, y_test)

print("Test Accuracy:", test_acc)

# Dự đoán một ảnh
predictions = model.predict(x_test[:5])

for i in range(5):
    print(f"Ảnh {i}: Dự đoán = {predictions[i].argmax()}, Nhãn thật = {y_test[i][0]}")