import os
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

def download_data():
    print("Downloading Tomato Leaf Dataset from HuggingFace...")
    # Using 'wellCh4n' as fallback to avoid 429 on lorenzoxi
    ds = load_dataset("wellCh4n/tomato-leaf-disease-image")
    
    # Dataset structure on HF usually has 'train' and 'validation' or just 'train'
    # We will split if necessary, but this dataset has efficient splits.
    
    output_dir = "data/tomato"
    os.makedirs(output_dir, exist_ok=True)
    
    splits = ds.keys()
    print(f"Found splits: {splits}")
    
    for split in splits:
        print(f"Processing {split} split...")
        dataset = ds[split]
        
        # Iterate and save
        for i, item in tqdm(enumerate(dataset), total=len(dataset)):
            image = item['image']
            label = item['label']
            
            # If label is an int, get the name
            if isinstance(label, int):
                label_name = dataset.features['label'].int2str(label)
            else:
                label_name = str(label)
                
            # Create class folder
            class_dir = os.path.join(output_dir, split, label_name)
            os.makedirs(class_dir, exist_ok=True)
            
            # Save image
            image_path = os.path.join(class_dir, f"{i}.jpg")
            
            # Conversions for compatibility
            if image.mode != 'RGB':
                image = image.convert('RGB')
                
            image.save(image_path)
            
    print("Download and Extraction Complete!")
    print(f"Data saved to {output_dir}")

if __name__ == "__main__":
    download_data()
