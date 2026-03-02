
import tensorflow as tf
import os
import glob
from tensorflow.keras.layers import Rescaling, RandomFlip, RandomRotation, RandomZoom

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DATA_DIR = 'dataset'

def get_class_names():
    if not os.path.exists(DATA_DIR):
        return []
    return sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])

def load_data(validation_split=0.2):
    print(f"Loading data from {DATA_DIR}...")
    
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=validation_split,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=validation_split,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )
    
    class_names = train_ds.class_names
    print(f"Class names: {class_names}")
    
    # Configure dataset for performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    return train_ds, val_ds, class_names

def get_augmentation_layer():
    data_augmentation = tf.keras.Sequential([
        Rescaling(1./255),
        RandomFlip("horizontal"),
        RandomRotation(0.1),
        RandomZoom(0.1),
    ])
    return data_augmentation

def get_rescaling_layer():
    return Rescaling(1./255)
