
import argparse
import os
import json
import matplotlib.pyplot as plt
import tensorflow as tf
from data_loader import load_data, get_class_names
from model_factory import create_cnn_from_scratch, create_transfer_model

MODELS_DIR = 'models'
RESULTS_DIR = 'results'

if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

def plot_history(history, model_name):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title(f'{model_name} Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title(f'{model_name} Loss')
    
    plt.savefig(os.path.join(RESULTS_DIR, f'{model_name}_history.png'))
    plt.close()

def main(model_name, epochs):
    print(f"Starting training for {model_name} with {epochs} epochs...")
    
    # Load Data
    train_ds, val_ds, class_names = load_data()
    num_classes = len(class_names)
    
    # Build Model
    if model_name == 'CNN':
        model = create_cnn_from_scratch(num_classes)
    else:
        model = create_transfer_model(model_name, num_classes)
    
    model.summary()
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(MODELS_DIR, f'{model_name}_best.h5'),
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True
        )
    ]
    
    # Train
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks
    )
    
    # Save Final Model
    model.save(os.path.join(MODELS_DIR, f'{model_name}_final.h5'))
    
    # Plot
    plot_history(history, model_name)
    
    # Save Metrics
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    
    metrics = {
        'model': model_name,
        'accuracy': final_acc,
        'val_accuracy': final_val_acc,
        'loss': final_loss,
        'val_loss': final_val_loss,
        'epochs_trained': len(history.history['loss'])
    }
    
    with open(os.path.join(RESULTS_DIR, f'{model_name}_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Training complete for {model_name}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Fish Classification Model')
    parser.add_argument('--model', type=str, default='CNN', 
                        choices=['CNN', 'VGG16', 'ResNet50', 'MobileNet', 'InceptionV3', 'EfficientNetB0'],
                        help='Model architecture to train')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    
    args = parser.parse_args()
    main(args.model, args.epochs)
