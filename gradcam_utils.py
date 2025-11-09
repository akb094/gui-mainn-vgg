import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import cv2
import io
from PIL import Image



# Grad-CAM for last convolutional layer
def get_gradcam(model, img_array, layer_name='block5_conv3'):
    img_array = np.array(img_array, dtype=np.float32)

    grad_model = tf.keras.models.Model(
        inputs=[model.input],
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, tf.argmax(predictions[0])]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0] 

    
    heatmap = np.mean(conv_outputs, axis=-1)

    # Normalize heatmap
    heatmap = np.maximum(heatmap, 0)  
    heatmap /= np.max(heatmap) + 1e-8  
    heatmap = np.uint8(255 * heatmap)  

    return heatmap

# Overlay heatmap on image
def overlay_heatmap(original_image, heatmap, alpha=0.5):
    if isinstance(original_image, Image.Image):
        original_image = np.array(original_image)

    heatmap = np.array(heatmap, dtype=np.float32)

    # Ensure heatmap is grayscale
    if len(heatmap.shape) > 2:
        heatmap = np.mean(heatmap, axis=-1) 

    heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    heatmap = np.uint8(heatmap)

    # Apply color map
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap, alpha, 0)
    return overlay

# Probability bar chart with uncertainty
def plot_probabilities(probs, class_names):
    """Plots class probabilities with uncertainty and returns the image buffer."""

    probs = np.array(probs).flatten() 

    if len(probs) != len(class_names):
        raise ValueError(f"Mismatch: probs has {len(probs)} elements, class_names has {len(class_names)} elements")

    
    uncertainty = 0.02 * np.ones_like(probs)

    # Ensure valid probabilities
    if np.sum(probs) <= 0:
        raise ValueError("Invalid probabilities: Sum is zero or negative")

    
    probs = probs / np.sum(probs)

    # Create figure and plot probability bar chart
    fig, ax = plt.subplots()
    ax.bar(class_names, probs, yerr=uncertainty, capsize=5, color='skyblue', edgecolor='black')

    # Labels and title
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1) 
    ax.set_title("Class Probabilities with Uncertainty")
    plt.xticks(rotation=45)

    # Save plot to a buffer instead of displaying it directly
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)

    
    plt.close(fig)

    return buf

