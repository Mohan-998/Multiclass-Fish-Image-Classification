
import tensorflow as tf
from tensorflow.keras import layers, models, Input
from tensorflow.keras.applications import VGG16, ResNet50, MobileNet, InceptionV3, EfficientNetB0
from tensorflow.keras.applications import vgg16, resnet50, mobilenet, inception_v3

def create_cnn_from_scratch(num_classes, input_shape=(224, 224, 3)):
    inputs = Input(shape=input_shape)
    
    # Rescale [0, 255] -> [0, 1]
    rescale = layers.Rescaling(1./255)(inputs)
    
    # Simple Augmentation
    x = layers.RandomFlip("horizontal")(rescale)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)

    x = layers.Conv2D(32, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs, name="CNN_Scratch")
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def create_transfer_model(model_name, num_classes, input_shape=(224, 224, 3)):
    inputs = Input(shape=input_shape)
    
    # Augmentation first on raw images (0-255)
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    
    base_model = None
    
    # Apply preprocessing specific to the model
    if model_name == 'VGG16':
        x = layers.Lambda(vgg16.preprocess_input)(x)
        base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'ResNet50':
        x = layers.Lambda(resnet50.preprocess_input)(x)
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'MobileNet':
        x = layers.Lambda(mobilenet.preprocess_input)(x)
        base_model = MobileNet(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'InceptionV3':
        x = layers.Lambda(inception_v3.preprocess_input)(x)
        base_model = InceptionV3(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'EfficientNetB0':
        # EfficientNet expects 0-255 and handles scaling
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    base_model.trainable = False
    
    # Pass through base model
    x = base_model(x, training=False)
    
    # Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name=model_name)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
