import cv2
import numpy as np
import matplotlib.pyplot as plt

def segment_white_snow(image_path, output_mask_path='output/snow_mask.jpg', 
                       output_overlay_path='output/snow_overlay.jpg'):
    """
    Segment white snow in a mountain image using color segmentation.
    
    Parameters:
    - image_path: Path to the mountain image
    - output_mask_path: Path to save the binary snow mask
    - output_overlay_path: Path to save the overlay visualization
    
    Returns:
    - mask: Binary mask where white pixels indicate snow
    """
    
    # Load the image
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return None
    
    # Convert to different color spaces for better segmentation
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    
    # Method 1: RGB thresholding for white snow
    # Snow is typically high in all RGB channels
    lower_white_rgb = np.array([180, 180, 180])
    upper_white_rgb = np.array([255, 255, 255])
    mask_rgb = cv2.inRange(img_rgb, lower_white_rgb, upper_white_rgb)
    
    # Method 2: HSV thresholding
    # White/Snow has low saturation and high value
    lower_white_hsv = np.array([0, 0, 180])
    upper_white_hsv = np.array([180, 60, 255])
    mask_hsv = cv2.inRange(img_hsv, lower_white_hsv, upper_white_hsv)
    
    # Method 3: LAB color space
    # L channel (lightness) is high for snow
    l_channel, a_channel, b_channel = cv2.split(img_lab)
    _, mask_lab = cv2.threshold(l_channel, 200, 255, cv2.THRESH_BINARY)
    
    # Combine masks using bitwise operations
    mask_combined = cv2.bitwise_or(mask_rgb, mask_hsv)
    mask_combined = cv2.bitwise_and(mask_combined, mask_lab)
    
    # Apply morphological operations to clean up the mask
    kernel = np.ones((5, 5), np.uint8)
    
    # Remove small noise
    mask_cleaned = cv2.morphologyEx(mask_combined, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # Fill small holes
    mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Final mask
    mask_final = mask_cleaned
    
    # Save the mask
    cv2.imwrite(output_mask_path, mask_final)
    print(f"Snow mask saved to: {output_mask_path}")
    
    # Create colored overlay visualization
    snow_overlay = img_rgb.copy()
    # Highlight snow regions in cyan
    snow_overlay[mask_final == 255] = [0, 255, 255]
    
    # Create blended overlay
    blended = cv2.addWeighted(img_rgb, 0.7, snow_overlay, 0.3, 0)
    blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_overlay_path, blended_bgr)
    print(f"Snow overlay saved to: {output_overlay_path}")
    
    # Calculate snow coverage statistics
    total_pixels = img.shape[0] * img.shape[1]
    snow_pixels = np.sum(mask_final == 255)
    snow_percentage = (snow_pixels / total_pixels) * 100
    
    print(f"\nSnow Coverage Analysis:")
    print(f"  Total pixels: {total_pixels:,}")
    print(f"  Snow pixels: {snow_pixels:,}")
    print(f"  Snow coverage: {snow_percentage:.2f}%")
    
    # Visualization
    plt.figure(figsize=(18, 12))
    
    # Original image
    plt.subplot(3, 3, 1)
    plt.imshow(img_rgb)
    plt.title('Original Mountain Image')
    plt.axis('off')
    
    # RGB mask
    plt.subplot(3, 3, 2)
    plt.imshow(mask_rgb, cmap='gray')
    plt.title('RGB Segmentation')
    plt.axis('off')
    
    # HSV mask
    plt.subplot(3, 3, 3)
    plt.imshow(mask_hsv, cmap='gray')
    plt.title('HSV Segmentation')
    plt.axis('off')
    
    # LAB mask
    plt.subplot(3, 3, 4)
    plt.imshow(mask_lab, cmap='gray')
    plt.title('LAB Segmentation')
    plt.axis('off')
    
    # Combined mask
    plt.subplot(3, 3, 5)
    plt.imshow(mask_combined, cmap='gray')
    plt.title('Combined Mask')
    plt.axis('off')
    
    # Final cleaned mask
    plt.subplot(3, 3, 6)
    plt.imshow(mask_final, cmap='gray')
    plt.title('Final Snow Mask (Cleaned)')
    plt.axis('off')
    
    # Overlay visualization
    plt.subplot(3, 3, 7)
    plt.imshow(blended)
    plt.title('Snow Highlighted (Cyan)')
    plt.axis('off')
    
    # Segmented snow only
    plt.subplot(3, 3, 8)
    snow_only = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_final)
    plt.imshow(snow_only)
    plt.title('Segmented Snow Only')
    plt.axis('off')
    
    # Coverage pie chart
    plt.subplot(3, 3, 9)
    labels = ['Snow', 'Other']
    sizes = [snow_percentage, 100 - snow_percentage]
    colors = ['#ffffff', '#8b4513']
    explode = (0.1, 0)
    plt.pie(sizes, explode=explode, labels=labels, colors=colors, 
            autopct='%1.1f%%', shadow=True, startangle=90)
    plt.title('Snow Coverage Distribution')
    
    plt.tight_layout()
    plt.show()
    
    # Display color space analysis
    plt.figure(figsize=(15, 5))
    
    # RGB histogram
    plt.subplot(1, 3, 1)
    for i, color in enumerate(['r', 'g', 'b']):
        hist = cv2.calcHist([img], [i], mask_final, [256], [0, 256])
        plt.plot(hist, color=color, alpha=0.7, label=f'{color.upper()} channel')
    plt.title('Snow Region RGB Histogram')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # HSV histogram
    plt.subplot(1, 3, 2)
    for i, label in enumerate(['Hue', 'Saturation', 'Value']):
        hist = cv2.calcHist([img_hsv], [i], mask_final, [256], [0, 256])
        plt.plot(hist, alpha=0.7, label=label)
    plt.title('Snow Region HSV Histogram')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # LAB histogram
    plt.subplot(1, 3, 3)
    for i, label in enumerate(['L (Lightness)', 'A', 'B']):
        hist = cv2.calcHist([img_lab], [i], mask_final, [256], [0, 256])
        plt.plot(hist, alpha=0.7, label=label)
    plt.title('Snow Region LAB Histogram')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return mask_final


def custom_snow_segmentation(image_path, rgb_lower, rgb_upper, 
                             output_mask_path='output/snow_custom_mask.jpg'):
    """
    Segment snow with custom RGB thresholds.
    
    Parameters:
    - image_path: Path to the mountain image
    - rgb_lower: Lower RGB threshold [R, G, B]
    - rgb_upper: Upper RGB threshold [R, G, B]
    - output_mask_path: Path to save the mask
    """
    
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return None
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Apply custom thresholds
    mask = cv2.inRange(img_rgb, np.array(rgb_lower), np.array(rgb_upper))
    
    # Clean up
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Save
    cv2.imwrite(output_mask_path, mask)
    print(f"Custom snow mask saved to: {output_mask_path}")
    
    # Display
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img_rgb)
    plt.title('Original')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap='gray')
    plt.title('Custom Snow Mask')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return mask


# Example usage
if __name__ == "__main__":
    # Replace with your mountain image path
    image_path = "images/mountain.jpg"
    
    print("Segmenting white snow in mountain image...")
    print("=" * 60)
    
    # Automatic snow segmentation
    snow_mask = segment_white_snow(
        image_path,
        output_mask_path='output/snow_mask.jpg',
        output_overlay_path='output/snow_overlay.jpg'
    )
    
    # Custom segmentation with adjustable thresholds (uncomment to use)
    # custom_snow_segmentation(
    #     image_path,
    #     rgb_lower=[170, 170, 170],
    #     rgb_upper=[255, 255, 255],
    #     output_mask_path='output/snow_custom_mask.jpg'
    # )
    
    print("\n" + "=" * 60)
    print("Snow segmentation completed successfully!")
    print("\nColor segmentation approaches used:")
    print("  1. RGB: High values in all channels (R, G, B > 180)")
    print("  2. HSV: Low saturation + high value (white/bright areas)")
    print("  3. LAB: High lightness channel (L > 200)")
    print("\nOutput files:")
    print("  - snow_mask.jpg: Binary mask of snow regions")
    print("  - snow_overlay.jpg: Visual overlay on original image")