# ✅ Add this import block at the top of your file
from tf_keras_vis.gradcam import Gradcam, GuidedBackprop
from tf_keras_vis.utils.model_modifiers import ReplaceToLinear
from tf_keras_vis.utils.scores import CategoricalScore

# ✅ Add this method to your Gui class

def generate_guided_gradcam(self, model, input_tensor, class_index):
    import numpy as np

    # Ensure model last activation is linear for visualization
    model.layers[-1].activation = tf.keras.activations.linear

    # Score for specific class
    score = CategoricalScore([class_index])

    # Grad-CAM
    gradcam = Gradcam(model, model_modifier=ReplaceToLinear(), clone=True)
    cam = gradcam(score, input_tensor)[0]

    # Guided Backprop
    gbp = GuidedBackprop(model)
    gbp_output = gbp(score, input_tensor)[0]

    # Combine to get Guided Grad-CAM
    guided_gradcam = np.multiply(cam[..., np.newaxis], gbp_output)

    return cam, gbp_output, guided_gradcam

# ✅ Add this toggle method to your Gui class

def toggle_gradcam_view(self):
    self.show_guided = not getattr(self, 'show_guided', True)
    self.update_gradcam_view()

# ✅ Add this method to update view

def update_gradcam_view(self):
    heatmap = self.guided_gradcam if getattr(self, 'show_guided', True) else self.raw_cam
    heatmap_img = np.sum(heatmap, axis=-1) if heatmap.ndim == 3 else heatmap
    heatmap_img = (heatmap_img - heatmap_img.min()) / (heatmap_img.max() - heatmap_img.min())
    heatmap_img = np.uint8(255 * heatmap_img)
    heatmap_img = cv2.applyColorMap(heatmap_img, cv2.COLORMAP_JET)

    original_cv = np.array(self.mriImage.resize((224, 224)))
    if original_cv.shape[-1] == 4:
        original_cv = cv2.cvtColor(original_cv, cv2.COLOR_RGBA2RGB)
    overlayed = cv2.addWeighted(original_cv, 0.6, heatmap_img, 0.4, 0)

    # Draw top-N bounding boxes on top influential regions
    threshold_val = int(heatmap_img.max() * 0.6)
    gray_mask = cv2.cvtColor(heatmap_img, cv2.COLOR_BGR2GRAY)
    _, binary_mask = cv2.threshold(gray_mask, threshold_val, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    top_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]  # Top 3

    for contour in top_contours:
        if cv2.contourArea(contour) < 10:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(overlayed, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cam_img_pil = Image.fromarray(cv2.cvtColor(overlayed, cv2.COLOR_BGR2RGB)).resize((300, 300))
    self.gradcam_image = ImageTk.PhotoImage(cam_img_pil)
    self.gradcam_label.config(image=self.gradcam_image)

# ✅ Modify your check() logic to use toggle feature
pred_class, confidence, _, probs = predict(self.model, img_array)
class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
probs = np.array(probs).flatten()

cam, gbp_output, guided_gradcam = self.generate_guided_gradcam(self.model, img_array, pred_class)
self.raw_cam = cam
self.guided_gradcam = guided_gradcam
self.gradcam_data = guided_gradcam
self.show_guided = True

self.update_gradcam_view()

# ✅ Add button in your UI init method to toggle view
# tkinter.Button(self.FirstFrame.getFrames(), ...
toggle_btn = tkinter.Button(self.FirstFrame.getFrames(), text="Toggle Grad-CAM Mode", command=self.toggle_gradcam_view)
toggle_btn.place(x=250, y=650)

# 🔁 Rest of your logic for result text and probability chart remains unchanged
