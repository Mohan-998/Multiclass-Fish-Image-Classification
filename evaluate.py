
import os
import glob
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from data_loader import load_data, get_class_names

MODELS_DIR = 'models'
RESULTS_DIR = 'results'

def load_best_model():
    # Find all metrics json files
    json_files = glob.glob(os.path.join(RESULTS_DIR, '*_metrics.json'))
    best_model_name = None
    best_acc = 0.0
    
    metrics_summary = []
    
    for f in json_files:
        with open(f, 'r') as file:
            data = json.load(file)
            metrics_summary.append(data)
            if data['val_accuracy'] > best_acc:
                best_acc = data['val_accuracy']
                best_model_name = data['model']
    
    print("Model Comparison:")
    for m in metrics_summary:
        print(f"  {m['model']}: Val Accuracy = {m['val_accuracy']:.4f}, Val Loss = {m['val_loss']:.4f}")
    
    if best_model_name:
        print(f"\nBest Model: {best_model_name} with Validation Accuracy: {best_acc:.4f}")
        return best_model_name
    else:
        print("No trained models found.")
        return None

def evaluate_model(model_name):
    model_path = os.path.join(MODELS_DIR, f'{model_name}_best.h5')
    if not os.path.exists(model_path):
        print(f"Model file {model_path} not found.")
        return

    print(f"Loading {model_name} from {model_path}...")
    
    custom_objects = {}
    if model_name == 'MobileNet':
        from tensorflow.keras.applications import mobilenet
        custom_objects['preprocess_input'] = mobilenet.preprocess_input
    elif model_name == 'VGG16':
        from tensorflow.keras.applications import vgg16
        custom_objects['preprocess_input'] = vgg16.preprocess_input
    elif model_name == 'ResNet50':
        from tensorflow.keras.applications import resnet50
        custom_objects['preprocess_input'] = resnet50.preprocess_input
    elif model_name == 'InceptionV3':
        from tensorflow.keras.applications import inception_v3
        custom_objects['preprocess_input'] = inception_v3.preprocess_input
        
    try:
        model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        # Try without custom objects or fail gracefully
        try:
            model = tf.keras.models.load_model(model_path)
        except:
            raise e
    
    _, val_ds, class_names = load_data()
    
    # Get true labels and predictions
    y_true = []
    y_pred = []
    
    print("Evaluating on Validation Set...")
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Classification Report
    print("\nClassification Report:")
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.savefig(os.path.join(RESULTS_DIR, f'{model_name}_confusion_matrix.png'))
    plt.close()
    
    # Save Best Model as best_fish_model.h5
    best_model_path = 'best_fish_model.h5'
    model.save(best_model_path)
    print(f"Saved best model to {best_model_path}")

if __name__ == "__main__":
    best_model = load_best_model()
    if best_model:
        evaluate_model(best_model)
