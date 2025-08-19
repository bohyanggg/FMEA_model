import tensorflow as tf
import coremltools as ct
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Model definition function
def create_model():
    num_classes = 7
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, (5, 5), activation='relu', input_shape=(48, 48, 1)),
        tf.keras.layers.MaxPooling2D(pool_size=(5, 5), strides=(2, 2)),

        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.AveragePooling2D(pool_size=(3, 3), strides=(2, 2)),

        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.AveragePooling2D(pool_size=(3, 3), strides=(2, 2)),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(1024, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1024, activation='relu'),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

# # Load dataset
# df = pd.read_csv('fer2013.csv')

# # Map pixel values
# X = np.array([np.fromstring(pixels, dtype=int, sep=' ').reshape(48, 48, 1) for pixels in df['pixels']])
# X = X.astype('float32') / 255.0  # Normalize

# # Encode labels
# y = to_categorical(df['emotion'].values, num_classes=7)

# # Train-test split
# X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)



# Create model and load weights
model = create_model()
model.load_weights('facial_expression_model_weights.h5')

# Save model in h5 format
model.save('facial_expression_model.h5')

# Convert model to CoreML
coreml_model = ct.convert('facial_expression_model.h5',
                          source='tensorflow',
                          inputs=[ct.ImageType(shape=(1, 48, 48, 1), scale=1/255.0, bias=0, color_layout=ct.colorlayout.GRAYSCALE)],
                          minimum_deployment_target=ct.target.iOS13)

# Save CoreML model
coreml_model.save('FacialExpressionModel.mlpackage')