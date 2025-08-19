import tensorflow as tf
import coremltools as ct
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Model definition function
def create_model():
    num_classes = 7
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, (5, 5), activation='relu', kernel_initializer='he_normal', input_shape=(48, 48, 1)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(pool_size=(5, 5), strides=(2, 2)),

        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_normal'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.AveragePooling2D(pool_size=(3, 3), strides=(2, 2)),

        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_normal'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_normal'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.AveragePooling2D(pool_size=(3, 3), strides=(2, 2)),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(1024, activation='relu', kernel_initializer='he_normal'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1024, activation='relu', kernel_initializer='he_normal'),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

img_size = (48, 48)
batch_size = 64

raw_train_ds = tf.keras.utils.image_dataset_from_directory(
    'train',
    label_mode='categorical',
    color_mode='grayscale',
    image_size=img_size,
    batch_size=batch_size,
    shuffle=True
)

raw_val_ds = tf.keras.utils.image_dataset_from_directory(
    'test',
    label_mode='categorical',
    color_mode='grayscale',
    image_size=img_size,
    batch_size=batch_size,
    shuffle=False
)

class_names = raw_train_ds.class_names

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

train_ds = raw_train_ds.map(lambda x, y: (data_augmentation(x), y))

normalization_layer = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = raw_val_ds.map(lambda x, y: (normalization_layer(x), y))

y_train_all = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in raw_train_ds])
class_weights = compute_class_weight('balanced', classes=np.unique(y_train_all), y=y_train_all)
class_weight_dict = dict(enumerate(class_weights))

model = create_model()
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint = ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=60,
    class_weight=class_weight_dict,
    callbacks=[early_stop, checkpoint]
)

from sklearn.metrics import classification_report
import numpy as np

y_pred_probs = model.predict(val_ds)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.concatenate([np.argmax(y, axis=1) for _, y in val_ds])

print(classification_report(y_true, y_pred, target_names=class_names))

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.legend()
plt.title('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title('Loss')
plt.show()

import seaborn as sns
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

model.save("my_facial_model.h5")