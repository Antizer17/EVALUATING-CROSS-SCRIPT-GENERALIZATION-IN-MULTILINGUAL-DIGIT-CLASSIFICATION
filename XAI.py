# lime_explainer_random.py
import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
import random  # ← ADD THIS IMPORT
from lime import lime_image
from skimage.segmentation import mark_boundaries

# Load model
model = tf.keras.models.load_model(r"D:\Sameer\CSE424\bangla_mnist_cnn.h5")
print("✓ Model loaded")

# Input shape
_, H, W, C = model.input_shape
print(f"Input shape: {H}x{W}x{C}")

# Create LIME explainer
explainer = lime_image.LimeImageExplainer()

def model_predict_fn(images):
    """Wrapper function for model prediction that LIME expects"""
    # Convert images to model input format
    if len(images.shape) == 4 and images.shape[-1] == 3:  # RGB from LIME
        # Convert RGB to grayscale by taking mean across channels
        images = np.mean(images, axis=-1, keepdims=True)
    
    # Ensure correct shape and type
    images = images.astype('float32')
    
    # If images are in 0-255 range, normalize to 0-1
    if images.max() > 1.0:
        images = images / 255.0
    
    # Make predictions
    predictions = model.predict(images, verbose=0)
    return predictions

def create_test_digit(digit, is_bangla=True):
    """Create a clean test digit WITHOUT font issues"""
    img = np.zeros((H, W, 3), dtype=np.uint8)  # RGB for LIME
    
    if is_bangla:
        # Instead of using text, create simple shapes that look like digits
        if digit == 0:
            # Circle for 0
            cv2.circle(img, (W//2, H//2), H//3, (255, 255, 255), 3)
        elif digit == 1:
            # Vertical line for 1
            cv2.line(img, (W//2, H//4), (W//2, 3*H//4), (255, 255, 255), 3)
        elif digit == 2:
            # Simple 2 shape
            cv2.line(img, (W//3, H//4), (2*W//3, H//4), (255, 255, 255), 3)
            cv2.line(img, (2*W//3, H//4), (W//3, 3*H//4), (255, 255, 255), 3)
            cv2.line(img, (W//3, 3*H//4), (2*W//3, 3*H//4), (255, 255, 255), 3)
        else:
            # For other digits, use simple patterns
            cv2.putText(img, str(digit), (W//3, 2*H//3), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    else:
        # For MNIST digits, use standard font (should work)
        cv2.putText(img, str(digit), (W//3, 2*H//3), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return img

def load_real_image(image_path):
    """Load a real image from dataset"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to model input size
    img = cv2.resize(img, (W, H))
    
    return img

def get_random_image_path(folder_path):
    """Get a RANDOM image path from folder - UPDATED FOR RANDOMNESS"""
    if not os.path.exists(folder_path):
        return None
    
    images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not images:
        return None
    
    # RANDOM SELECTION - different each time!
    random_image = random.choice(images)
    return os.path.join(folder_path, random_image)

def explain_with_lime(image, top_labels=5, num_features=10, num_samples=1000):
    """Explain image using LIME"""
    print("Generating LIME explanation...")
    
    # Explain the image
    explanation = explainer.explain_instance(
        image.astype('double'),
        model_predict_fn,
        top_labels=top_labels,
        num_features=num_features,
        num_samples=num_samples
    )
    
    return explanation

def visualize_lime_explanation(original_img, explanation, predicted_class, confidence, image_name, actual_label=None):
    """Visualize LIME explanation with CLEAR labels"""
    # Get class names
    class_names = [f'Bangla_{i}' for i in range(10)] + [f'MNIST_{i}' for i in range(10)]
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Original image - CLEARER TITLE
    axes[0, 0].imshow(original_img)
    
    # Build accurate title
    title_parts = []
    title_parts.append(f'Image: {image_name}')
    if actual_label is not None:
        title_parts.append(f'Contains: {class_names[actual_label]}')
    title_parts.append(f'Predicted: {class_names[predicted_class]}')
    title_parts.append(f'Confidence: {confidence:.3f}')
    
    # Add correctness indicator
    if actual_label is not None:
        if predicted_class == actual_label:
            title_parts.append('✅ CORRECT')
        else:
            title_parts.append('❌ WRONG')
    
    axes[0, 0].set_title('\n'.join(title_parts))
    axes[0, 0].axis('off')
    
    # LIME explanation for top class
    try:
        temp, mask = explanation.get_image_and_mask(
            predicted_class,
            positive_only=True,
            num_features=10,
            hide_rest=False
        )
        axes[0, 1].imshow(mark_boundaries(temp, mask))
        axes[0, 1].set_title('LIME: Positive Features')
        axes[0, 1].axis('off')
        
        # Positive and negative features
        temp, mask = explanation.get_image_and_mask(
            predicted_class,
            positive_only=False,
            num_features=10,
            hide_rest=False
        )
        axes[0, 2].imshow(mark_boundaries(temp, mask))
        axes[0, 2].set_title('LIME: Positive (Green) & Negative (Red)')
        axes[0, 2].axis('off')
        
        # Only positive features
        temp, mask = explanation.get_image_and_mask(
            predicted_class,
            positive_only=True,
            num_features=10,
            hide_rest=True
        )
        axes[1, 0].imshow(mark_boundaries(temp, mask))
        axes[1, 0].set_title('LIME: Only Positive Features')
        axes[1, 0].axis('off')
        
    except Exception as e:
        print(f"Error in LIME visualization: {e}")
        for i in range(1, 4):
            axes[0, i].text(0.5, 0.5, 'Visualization Error', ha='center', va='center', transform=axes[0, i].transAxes)
            axes[0, i].axis('off')
    
    # Prediction confidence bar chart
    try:
        probs = model_predict_fn(np.expand_dims(original_img, axis=0))[0]
        top_n = min(8, len(probs))
        top_indices = np.argsort(probs)[-top_n:][::-1]
        top_classes = [class_names[i] for i in top_indices]
        top_probs = probs[top_indices]
        
        axes[1, 1].barh(range(top_n), top_probs)
        axes[1, 1].set_yticks(range(top_n))
        axes[1, 1].set_yticklabels(top_classes)
        axes[1, 1].set_title(f'Top {top_n} Predictions')
        axes[1, 1].set_xlabel('Probability')
        axes[1, 1].set_xlim(0, 1)
    except:
        axes[1, 1].text(0.5, 0.5, 'Prediction Error', ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].axis('off')
    
    # Additional info
    axes[1, 2].text(0.5, 0.5, f'LIME Explanation\nImage: {image_name}\nClass: {predicted_class}\nConf: {confidence:.3f}', 
                   ha='center', va='center', transform=axes[1, 2].transAxes)
    axes[1, 2].set_title('Analysis Info')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.show()

def analyze_single_image(image, image_name="test_image", actual_label=None):
    """Analyze a single image with LIME"""
    try:
        print(f"\nAnalyzing image: {image_name}")
        
        # Get prediction
        img_float = image.astype('float32') / 255.0
        if len(img_float.shape) == 3 and img_float.shape[-1] == 3:  # RGB
            img_float = np.mean(img_float, axis=-1, keepdims=True)  # Convert to grayscale
        
        prediction = model.predict(np.expand_dims(img_float, axis=0), verbose=0)
        predicted_class = np.argmax(prediction[0])
        confidence = prediction[0][predicted_class]
        
        print(f"Predicted class: {predicted_class}, Confidence: {confidence:.4f}")
        
        # Explain with LIME
        explanation = explain_with_lime(image)
        
        # Visualize
        visualize_lime_explanation(image, explanation, predicted_class, confidence, image_name, actual_label)
        
        return {
            'filename': image_name,
            'predicted_class': predicted_class,
            'confidence': confidence,
            'explanation': explanation
        }
        
    except Exception as e:
        print(f"❌ Error analyzing image: {e}")
        import traceback
        traceback.print_exc()
        return None

def analyze_real_images_from_folder(folder_path, max_images=3):
    """Analyze REAL RANDOM images from a folder"""
    results = []
    
    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        return results
    
    # Get RANDOM images from each digit folder
    for digit in range(10):  # Check all digits 0-9
        digit_dir = os.path.join(folder_path, str(digit))
        if os.path.exists(digit_dir) and len(results) < max_images:
            # GET RANDOM IMAGE - different each time!
            image_path = get_random_image_path(digit_dir)
            if image_path:
                try:
                    print(f"\nLoading RANDOM image from digit {digit}: {os.path.basename(image_path)}")
                    img = load_real_image(image_path)
                    result = analyze_single_image(img, f"digit_{digit}_{os.path.basename(image_path)}", actual_label=digit)
                    if result:
                        results.append(result)
                except Exception as e:
                    print(f"❌ Error with {image_path}: {e}")
    
    return results

# Main execution
if __name__ == "__main__":
    print("=== LIME Explainable AI Analysis (RANDOM IMAGES) ===")
    
    results = []
    
    # Test with synthetic images first
    print("1. Testing with synthetic images...")
    for digit in [0, 1, 2]:
        # Test Bangla-like shapes
        test_img = create_test_digit(digit, is_bangla=True)
        result = analyze_single_image(test_img, f"synth_bangla_{digit}", actual_label=digit)
        if result:
            results.append(result)
        
        # Test MNIST-like digits
        test_img = create_test_digit(digit, is_bangla=False)
        result = analyze_single_image(test_img, f"synth_mnist_{digit}", actual_label=digit + 10)  # MNIST labels are 10-19
        if result:
            results.append(result)
    
    # Test with RANDOM real images
    print("\n2. Testing with RANDOM real images...")
    bangla_dir = r"D:\Sameer\CSE424\BanglaLekha-Isolated\digits_processed"
    real_results = analyze_real_images_from_folder(bangla_dir, max_images=3)
    results.extend(real_results)
    
    print(f"\n✅ LIME analysis complete!")
    print(f"Total images analyzed: {len(results)}")
    
    # Print summary
    print("\n=== Analysis Summary ===")
    class_names = [f'Bangla_{i}' for i in range(10)] + [f'MNIST_{i}' for i in range(10)]
    
    correct = 0
    for result in results:
        pred_class_name = class_names[result['predicted_class']]
        # Check if filename contains actual label info
        actual_digit = None
        if 'digit_' in result['filename']:
            try:
                actual_digit = int(result['filename'].split('_')[1])
                actual_class_name = class_names[actual_digit]
                status = "✅" if result['predicted_class'] == actual_digit else "❌"
                if result['predicted_class'] == actual_digit:
                    correct += 1
            except:
                actual_class_name = "Unknown"
                status = "⚪"
        else:
            actual_class_name = "Synthetic"
            status = "⚪"
        
        print(f"{status} Image: {result['filename']}")
        print(f"   Predicted: {pred_class_name}")
        print(f"   Confidence: {result['confidence']:.3f}")
        if actual_class_name != "Unknown":
            print(f"   Actual: {actual_class_name}")
        print()
    
    # Calculate accuracy
    if correct > 0:
        accuracy = (correct / len(results)) * 100
        print(f"📊 Accuracy: {accuracy:.1f}% ({correct}/{len(results)} correct)")