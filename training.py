import tensorflow as tf
from tensorflow.keras import layers, models
import tensorflow_datasets as tfds

(ds_train, ds_test), ds_info = tfds.load(
    "emnist/byclass",
    split=["train", "test"],
    as_supervised=True,
    with_info=True,
)

num_classes = ds_info.features["label"].num_classes

def preprocess(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    # Fix EMNIST orientation
    image = tf.image.rot90(image, k=1)
    image = tf.image.flip_left_right(image)
    return image, label

# Light augmentation for handwriting
augment = tf.keras.Sequential(
    [
        layers.RandomRotation(0.08),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomZoom(0.08, 0.08),
    ],
    name="augment",
)

def preprocess_train(image, label):
    image, label = preprocess(image, label)
    image = augment(image, training=True)
    return image, label

batch_size = 128

ds_train = (
    ds_train
    .map(preprocess_train, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(10_000)
    .batch(batch_size)
    .prefetch(tf.data.AUTOTUNE)
)

ds_test = (
    ds_test
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(batch_size)
    .prefetch(tf.data.AUTOTUNE)
)

model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Dropout(0.2),

    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Dropout(0.3),

    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-5,
    ),
]

model.fit(ds_train, epochs=20, validation_data=ds_test, callbacks=callbacks)
model.evaluate(ds_test)
model.save("emnist_model.h5")
