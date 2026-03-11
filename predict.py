import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
from skimage.transform import resize
from unet import UnetInference


def predict_with_split_and_merge(image, predictor_top, predictor_bottom):
    """
    Splits the image into four quadrants, applies the respective models
    to the top and bottom halves, and merges the results.
    """
    w, h = image.size
    mid_w, mid_h = w // 2, h // 2

    # 1. Crop image into four quadrants
    img_tl = image.crop((0, 0, mid_w, mid_h))  # Top-Left
    img_tr = image.crop((mid_w, 0, w, mid_h))  # Top-Right
    img_bl = image.crop((0, mid_h, mid_w, h))  # Bottom-Left
    img_br = image.crop((mid_w, mid_h, w, h))  # Bottom-Right

    # 2. Perform inference (top model for upper half, bottom model for lower half)
    res_tl = predictor_top.detect_image(img_tl)
    res_tr = predictor_top.detect_image(img_tr)
    res_bl = predictor_bottom.detect_image(img_bl)
    res_br = predictor_bottom.detect_image(img_br)

    # 3. Merge the predicted quadrants back into a single image
    merged_image = Image.new(res_tl.mode, (w, h))
    merged_image.paste(res_tl, (0, 0))
    merged_image.paste(res_tr, (mid_w, 0))
    merged_image.paste(res_bl, (0, mid_h))
    merged_image.paste(res_br, (mid_w, mid_h))

    return merged_image


def post_process_mask(pil_image, area_threshold=125):
    """
    Applies morphological opening and connected component filtering
    to remove isolated noise and preserve continuous layers.
    """
    # 1. Convert to OpenCV grayscale format
    img_gray = np.array(pil_image.convert('L'))

    # 2. Binarize and invert: target layers become white (255), background black (0)
    _, binary_image = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY_INV)

    # 3. Morphological opening (erosion followed by dilation) with a 3x3 kernel
    kernel_3x3 = np.ones((3, 3), np.uint8)
    opened_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel_3x3)

    # 4. Connected component analysis to filter out small noisy areas
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened_image, connectivity=8)

    cleaned_image = np.zeros_like(opened_image)
    for i in range(1, num_labels):  # Skip background (label 0)
        if stats[i, cv2.CC_STAT_AREA] >= area_threshold:
            cleaned_image[labels == i] = 255

    # 5. Optional: Erode to thin the lines (uncomment if necessary)
    # kernel_erode = np.ones((3, 3), np.uint8)
    # cleaned_image = cv2.erode(cleaned_image, kernel_erode, iterations=1)

    # 6. Invert back: target layers become black (0), background white (255)
    final_array = cv2.bitwise_not(cleaned_image)

    # 7. Convert back to PIL RGB image format
    return Image.fromarray(final_array).convert('RGB')


def save_or_show_with_axes(image, save_path=None, target_width=1800, target_height=1000):
    """
    Resizes the predicted mask (anti-aliased), adds custom geospatial/time axes,
    and saves or displays the final figure.
    """
    img = np.array(image)

    if len(img.shape) == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    elif len(img.shape) == 2:
        img = np.stack([img] * 3, axis=-1)

    # Resize image to target dimensions to avoid aliasing artifacts
    img_resized = resize(img, (target_height, target_width), anti_aliasing=True)
    height, width = img_resized.shape[:2]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(img_resized)

    # Configure Y-axis (Time/Depth)
    ax.set_ylabel('Time(ns)', fontsize=30, fontname='Times New Roman')
    num_y_labels = 7
    y_ticks = np.linspace(0, height, num_y_labels)
    y_labels = ['5000', '10000', '15000', '20000', '25000', '30000', '35000']
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontname='Times New Roman', fontsize=20)

    # Configure X-axis (Distance)
    ax.set_xlabel('Distance(km)', fontsize=30, fontname='Times New Roman')
    num_x_labels = 7
    x_ticks = np.linspace(0, width, num_x_labels)
    x_labels = ['0', '5', '10', '15', '20', '25', '30']
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, fontname='Times New Roman', fontsize=20)

    # Move X-axis labels and ticks to the top
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
        plt.close()


if __name__ == "__main__":
    # -------------------------------------------------------------------------
    # Execution Mode:
    # 'predict'     : Predict a single image from input path.
    # 'dir_predict' : Batch process all images in a folder and save results.
    # -------------------------------------------------------------------------
    mode = "dir_predict"

    dir_origin_path = "test_imgs"
    dir_save_path = "test_results"

    print("Loading models...")
    # Initialize extractors for shallow (top) and deep (bottom) structures
    predictor_top = UnetInference(model_path="./weights/test_weights_II.pth")
    predictor_bottom = UnetInference(model_path="./weights/test_weights_IR.pth")

    if mode == "predict":
        while True:
            img_path = input('Input image filename (or "quit" to exit): ')
            if img_path.lower() == 'quit':
                break
            try:
                image = Image.open(img_path)
            except Exception as e:
                print(f'Error opening image: {e}')
                continue
            else:
                # 1. Predict and merge
                merged_result = predict_with_split_and_merge(image, predictor_top, predictor_bottom)
                # 2. Morphological denoising
                cleaned_result = post_process_mask(merged_result, area_threshold=125)
                # 3. Display
                save_or_show_with_axes(cleaned_result, save_path=None)

    elif mode == "dir_predict":
        if not os.path.exists(dir_save_path):
            os.makedirs(dir_save_path)

        img_names = os.listdir(dir_origin_path)
        print(f"Processing images in {dir_origin_path}...")

        for img_name in tqdm(img_names):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                image_path = os.path.join(dir_origin_path, img_name)
                try:
                    image = Image.open(image_path)

                    # 1. Predict and merge
                    merged_result = predict_with_split_and_merge(image, predictor_top, predictor_bottom)

                    # 2. Morphological and connected-component denoising
                    cleaned_result = post_process_mask(merged_result, area_threshold=125)

                    # 3. Add custom axes and save
                    save_path = os.path.join(dir_save_path, img_name)
                    save_or_show_with_axes(cleaned_result, save_path=save_path)

                except Exception as e:
                    print(f"Error processing {img_name}: {e}")

    else:
        raise AssertionError("Please specify a valid mode: 'predict' or 'dir_predict'.")