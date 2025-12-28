from PIL import Image, ImageEnhance
import os
import random

def rotate_and_augment_with_masks(input_folder, masks_folder, output_folder):
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Get a list of all image files in the input folder
    image_files = [f for f in os.listdir(input_folder) if f.endswith(('.jpg', '.jpeg', '.png'))]

    # Iterate through each image file
    for image_file in image_files:
        # Construct the full path to the input image
        input_image_path = os.path.join(input_folder, image_file)

        # Open the original image
        original_image = Image.open(input_image_path)

        # Construct the full path to the corresponding mask
        mask_file = os.path.splitext(image_file)[0] + ".png"
        mask_path = os.path.join(masks_folder, mask_file)

        # Open the corresponding mask
        mask_image = Image.open(mask_path)

        # Perform 90° rotation from 0° to 360°
        for angle in range(0, 360, 90):
            rotated_image = original_image.rotate(angle)
            rotated_mask = mask_image.rotate(angle)

            # Apply random manipulations
            rotated_image = add_noise(rotated_image)
            rotated_image = adjust_brightness(rotated_image)
            rotated_image = adjust_color(rotated_image)

            # Apply the same manipulations to the mask
            rotated_mask = add_noise(rotated_mask)
            rotated_mask = adjust_brightness(rotated_mask)
            rotated_mask = adjust_color(rotated_mask)

            # Save the augmented image
            filename = f"augmented_{os.path.splitext(image_file)[0]}_{angle}_degrees.jpg"
            output_path = os.path.join(output_folder, filename)
            rotated_image.save(output_path)

            # Save the corresponding augmented mask
            mask_filename = f"augmented_{os.path.splitext(mask_file)[0]}_{angle}_degrees_mask.png"
            mask_output_path = os.path.join(output_folder, mask_filename)
            rotated_mask.save(mask_output_path)

            # Perform horizontal and vertical flipping
            flipped_horizontal = rotated_image.transpose(Image.FLIP_LEFT_RIGHT)
            flipped_vertical = rotated_image.transpose(Image.FLIP_TOP_BOTTOM)

            flipped_horizontal_mask = rotated_mask.transpose(Image.FLIP_LEFT_RIGHT)
            flipped_vertical_mask = rotated_mask.transpose(Image.FLIP_TOP_BOTTOM)

            # Save the horizontally flipped image
            filename_horizontal = f"augmented_{os.path.splitext(image_file)[0]}_{angle}_degrees_horizontal.jpg"
            output_path_horizontal = os.path.join(output_folder, filename_horizontal)
            flipped_horizontal.save(output_path_horizontal)

            # Save the corresponding horizontally flipped mask
            mask_filename_horizontal = f"augmented_{os.path.splitext(mask_file)[0]}_{angle}_degrees_mask_horizontal.png"
            mask_output_path_horizontal = os.path.join(output_folder, mask_filename_horizontal)
            flipped_horizontal_mask.save(mask_output_path_horizontal)

            # Save the vertically flipped image
            filename_vertical = f"augmented_{os.path.splitext(image_file)[0]}_{angle}_degrees_vertical.jpg"
            output_path_vertical = os.path.join(output_folder, filename_vertical)
            flipped_vertical.save(output_path_vertical)

            # Save the corresponding vertically flipped mask
            mask_filename_vertical = f"augmented_{os.path.splitext(mask_file)[0]}_{angle}_degrees_mask_vertical.png"
            mask_output_path_vertical = os.path.join(output_folder, mask_filename_vertical)
            flipped_vertical_mask.save(mask_output_path_vertical)

def add_noise(image):
    # Add random noise to the image
    # You can adjust the intensity of the noise as needed
    noisy_image = ImageEnhance.Color(image).enhance(random.uniform(0.8, 1.2))
    return noisy_image

def adjust_brightness(image):
    # Adjust the gamma (brightness) randomly
    # You can adjust the range of gamma values as needed
    gamma = random.uniform(0.5, 2.0)
    bright_image = ImageEnhance.Brightness(image).enhance(gamma)
    return bright_image

def adjust_color(image):
    # Change the colorimetry randomly
    # You can adjust the intensity of color change as needed
    color_image = ImageEnhance.Color(image).enhance(random.uniform(0.8, 1.2))
    return color_image

# Specify the input folder containing all original images
input_folder_path = "images"

# Specify the folder containing all segmentation masks
masks_folder_path = "masks"

# Specify the output folder for augmented images and masks
output_folder_path = "Enhanced"

# Call the function to perform data augmentation on all images in the input folder
rotate_and_augment_with_masks(input_folder_path, masks_folder_path, output_folder_path)
