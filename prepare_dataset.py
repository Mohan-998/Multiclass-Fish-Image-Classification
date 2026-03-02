
import os
import shutil
import glob

SOURCE_DIR = "images.cv_jzk6llhf18tm3k0kyttxz/data"
TARGET_DIR = "dataset"

def move_files():
    if not os.path.exists(SOURCE_DIR):
        print(f"Source directory {SOURCE_DIR} not found.")
        return

    if not os.path.exists(TARGET_DIR):
        os.makedirs(TARGET_DIR)

    # Walk through source directory looking for images
    # Structure: source/split/class/image.jpg
    # Target: dataset/class/image.jpg
    
    splits = ['train', 'test', 'val']
    
    total_moved = 0
    
    for split in splits:
        split_path = os.path.join(SOURCE_DIR, split)
        if not os.path.exists(split_path):
            continue
            
        classes = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
        
        for cls in classes:
            src_class_path = os.path.join(split_path, cls)
            # Create target class directory if not exists
            # We need to sanitize class names? They have weird prefixes like 'fish sea_food'.
            # Let's keep them as is for now to avoid collision, or simple sanitize.
            # actually, let's keep original names.
            
            target_class_path = os.path.join(TARGET_DIR, cls)
            if not os.path.exists(target_class_path):
                os.makedirs(target_class_path)
            
            images = [f for f in os.listdir(src_class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            for img in images:
                src_file = os.path.join(src_class_path, img)
                # Avoid overwriting if same filename exists in different splits (unlikely but possible)
                # Prepend split name just in case
                dst_filename = f"{split}_{img}"
                dst_file = os.path.join(target_class_path, dst_filename)
                
                shutil.copy2(src_file, dst_file)
                total_moved += 1
                
    print(f"Moved {total_moved} images to {TARGET_DIR}")

def print_stats():
    if not os.path.exists(TARGET_DIR):
        print("Target directory not found.")
        return

    classes = [d for d in os.listdir(TARGET_DIR) if os.path.isdir(os.path.join(TARGET_DIR, d))]
    print(f"Number of classes: {len(classes)}")
    
    for cls in classes:
        cls_path = os.path.join(TARGET_DIR, cls)
        count = len(os.listdir(cls_path))
        print(f"  Class '{cls}': {count} images")

if __name__ == "__main__":
    move_files()
    print_stats()
