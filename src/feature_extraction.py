import os
import cv2
import numpy as np
import pandas as pd
from skimage.restoration import denoise_wavelet
from skimage.feature import graycomatrix, graycoprops
from tqdm import tqdm

# Step 1: Load grayscale and resize
def load_images_from_folder(folder):
    images = []
    filenames = []
    for filename in os.listdir(folder):
        if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(folder, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (512, 512))
                images.append(img)
                filenames.append(filename)
    return images, filenames

# Step 2: Extract PRNU noise
def extract_prnu(image):
    image = image.astype(np.float32) / 255.0
    denoised = denoise_wavelet(image, channel_axis=None, rescale_sigma=True)
    prnu = image - denoised
    return prnu

# Step 3: Extract statistical and texture features
def extract_features(prnu):
    mean_val = np.mean(prnu)
    std_val = np.std(prnu)
    energy = np.sum(prnu ** 2)

    prnu_scaled = ((prnu - prnu.min()) / (prnu.max() - prnu.min()) * 255).astype(np.uint8)
    glcm = graycomatrix(prnu_scaled, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]

    return [mean_val, std_val, energy, contrast, homogeneity, correlation]

# Step 4: Main process
def main():
    folder_path = r'C:\Users\shahx\OneDrive\Documents\ML PROJECT\ML\data collection'
    images, filenames = load_images_from_folder(folder_path)
    print(f"Found {len(images)} images.")

    # Device Info
    Manufacturer = "OnePlus"
    DeviceName = "OnePlus Nord CE 2 Lite 5G"
    Unit_ID = "CPH2831"

    data = []

    for idx, (img, old_name) in enumerate(tqdm(zip(images, filenames), total=len(images), desc="Processing")):
        try:
            # Rename image
            file_ext = os.path.splitext(old_name)[1]
            new_name = f"image_{idx+1:03d}{file_ext}"
            old_path = os.path.join(folder_path, old_name)
            new_path = os.path.join(folder_path, new_name)
            if not os.path.exists(new_path):
                os.rename(old_path, new_path)

            # Extract PRNU and features
            prnu = extract_prnu(img)
            features = extract_features(prnu)

            # Append all info
            data.append([new_name] + features + [Manufacturer, DeviceName, Unit_ID])

        except Exception as e:
            print(f"Failed processing {old_name}: {e}")

    # Save to CSV
    columns = ['Filename', 'Mean', 'StdDev', 'Energy', 'Contrast', 'Homogeneity', 'Correlation',
               'Manufacturer', 'DeviceName', 'Unit_ID']
    df = pd.DataFrame(data, columns=columns)

    output_path = r'C:\Users\shahx\OneDrive\Documents\ML PROJECT\ML\oneplusfeatures.csv'
    df.to_csv(output_path, index=False)
    print(f"\nFeature extraction complete. CSV saved at: {output_path}")

# ✅ Correct entry point
if __name__ == "__main__":
    main()
