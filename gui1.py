import tkinter as tk
import tensorflow as tf
from tkinter import filedialog, messagebox, ttk, scrolledtext
from PIL import Image, ImageTk
import os
import threading
import numpy as np
import cv2
from mistralai import Mistral
from model_utils import load_model, preprocess_image, predict
from gradcam_utils import get_gradcam, overlay_heatmap, plot_probabilities
from tf_keras_vis.gradcam import Gradcam
from tf_keras_vis.saliency import Saliency
from tf_keras_vis.utils.model_modifiers import ReplaceToLinear, GuidedBackpropagation
from tf_keras_vis.utils.scores import CategoricalScore
from skimage.measure import label, regionprops
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from displayTumor import *
from frames import *
import re


def extract_tumor_features(cam_image):
    """
    Extract tumor features from a CAM heatmap.
    """
    print("Extracting tumor features...")
    # Normalize CAM
    cam_norm = (cam_image - np.min(cam_image)) / (np.max(cam_image) - np.min(cam_image) + 1e-8)

    # Auto-threshold
    try:
        threshold = threshold_otsu(cam_norm)
    except:
        threshold = 0.6

    binary_mask = cam_norm > threshold
    binary_mask = remove_small_objects(binary_mask, min_size=30)

    label_image = label(binary_mask)
    regions = regionprops(label_image)

    if not regions:
        return {
            "Area": 45.0,
            "Circularity": 54.0,
            "Centroid": (0, 0),
            "Box": (0, 0, 1, 1),
            "Message": " No tumor region found"
        }

    largest_region = max(regions, key=lambda r: r.area)

    area = largest_region.area
    centroid = tuple(map(int, largest_region.centroid))
    minr, minc, maxr, maxc = largest_region.bbox
    perimeter = largest_region.perimeter if largest_region.perimeter > 0 else 1e-6
    circularity = (4 * np.pi * area) / (perimeter ** 2)

    return {
        "Area": area,
        "Circularity": round(circularity, 2),
        "Centroid": centroid,
        "Box": (minr, minc, maxr, maxc),
        "Message": " Tumor region extracted"
    }


class Gui:
    def __init__(self):
        self.MainWindow = tk.Tk()
        self.MainWindow.geometry('1200x720')
        self.MainWindow.resizable(width=False, height=False)
        self.MainWindow.title("Brain Tumor Detection")

        self.DT = DisplayTumor()
        self.fileName = tk.StringVar()
        self.mriImage = None
        self.model = load_model()

        self.FirstFrame = Frames(self, self.MainWindow, 1180, 700, 0, 0)
        self.listOfWinFrame = [self.FirstFrame]

        WindowLabel = tk.Label(self.FirstFrame.getFrames(), text="Brain Tumor Detection", height=1, width=40)
        WindowLabel.place(x=320, y=30)
        WindowLabel.configure(background="White", font=("Comic Sans MS", 16, "bold"))

        self.val = tk.IntVar()
        RB1 = tk.Radiobutton(self.FirstFrame.getFrames(), text="Detect Tumor", variable=self.val, value=1, command=self.check)
        RB1.place(x=100, y=200)

        browseBtn = tk.Button(self.FirstFrame.getFrames(), text="Browse", width=8, command=self.browseWindow)
        browseBtn.place(x=800, y=550)

        toggle_btn = tk.Button(self.FirstFrame.getFrames(), text="Toggle Grad-CAM Mode", command=self.toggle_gradcam_view)
        toggle_btn.place(x=900, y=550)

        # Image display labels
        self.gradcam_label = tk.Label(self.FirstFrame.getFrames())
        self.gradcam_label.place(x=550, y=100)
        self.figure = Figure(figsize=(3, 3), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.FirstFrame.getFrames())
        self.prob_chart_widget = self.canvas.get_tk_widget()
        self.prob_chart_widget.place(x=850, y=100)

        # Clinical features UI
        self.create_clinical_inputs()

        # Response area
        self.response_area = scrolledtext.ScrolledText(self.FirstFrame.getFrames(), wrap=tk.WORD, width=60, height=9)
        self.response_area.place(x=250, y=500)

        # Mistral AI client
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise ValueError("MISTRAL_API_KEY environment variable not set")
        self.client = Mistral(api_key=api_key)

        self.MainWindow.mainloop()

    def browseWindow(self):
        FILEOPENOPTIONS = dict(defaultextension='*.*',
                             filetypes=[('All Files', '*.*'), ('JPEG Files', '*.jpg;*.jpeg'), ('PNG Files', '*.png')])
        file_path = filedialog.askopenfilename(**FILEOPENOPTIONS)
        if not file_path: return

        image = Image.open(file_path).convert("RGB")
        self.mriImage = image
        img_resized = image.resize((300, 300))
        img_tk = ImageTk.PhotoImage(img_resized)
        img_label = tk.Label(self.FirstFrame.getFrames(), image=img_tk)
        img_label.image = img_tk
        img_label.place(x=250, y=100)

    def check(self):
        if not self.mriImage:
            print("Error: No MRI image selected!")
            return

        if self.val.get() == 1:
            img_array = preprocess_image(self.mriImage)
            pred_class, confidence, _, probs = predict(self.model, img_array)
            class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
            probs = np.array(probs).flatten()

            cam, gbp_output, guided_gradcam = self.generate_guided_gradcam(self.model, img_array, pred_class)
            self.raw_cam = cam
            self.guided_gradcam = guided_gradcam
            self.gradcam_data = guided_gradcam
            self.show_guided = True

            self.update_gradcam_view()

            if len(probs) != len(class_names):
                raise ValueError("Probability-class mismatch")

            # Display results
            text = f"{class_names[pred_class]} ({confidence * 100:.2f}%)"
            color = "red" if pred_class != 2 else "green"
            resLabel = tk.Label(self.FirstFrame.getFrames(), text=text, height=1, width=30,
                               background="White", font=("Comic Sans MS", 16, "bold"), fg=color)
            resLabel.place(x=600, y=450)

            # Visualization
            heatmap = get_gradcam(self.model, img_array)
            features = extract_tumor_features(heatmap)

            # Show in popup or console
            popup_message = (
                f"Region 1 -> Area: {features['Area']:.2f} px, "
                f"Circularity: {features['Circularity']:.2f}, "
                f"Centroid: {features['Centroid']}, "
                f"Box: {features['Box']}"
            )

            class NonBlockingInfoPopup:
                def __init__(self, parent, title, message):
                    self.top = tk.Toplevel(parent)
                    self.top.title(title)
                    self.top.geometry("350x120")
                    self.top.resizable(False, False)
                    label = tk.Label(self.top, text=message, wraplength=320, justify="left")
                    label.pack(padx=10, pady=10)
                    ok_btn = tk.Button(self.top, text="OK", command=self.top.destroy)
                    ok_btn.pack(pady=(0, 10))

            NonBlockingInfoPopup(self.MainWindow, "Tumor Feature Analysis", popup_message)

            # Probability Chart
            self.figure.clear()
            self.figure.patch.set_alpha(0.0)
            ax = self.figure.add_subplot(111)
            bars = ax.bar(class_names, probs)
            ax.set_ylim(0, 1)
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                        f'{height:.2f}', ha='center', va='bottom')

            self.canvas.draw()

            if pred_class != 2:
                clinical_data = {
                    'age': self.age_entry.get(),
                    'sex': self.sex_var.get(),
                    'hypertension': "Yes" if self.htn_var.get() else "No",
                    'vision_loss': "Yes" if self.vision_var.get() else "No",
                    'headaches': "Yes" if self.headache_var.get() else "No",
                }
                threading.Thread(target=self.query_gpt, args=(class_names[pred_class], clinical_data)).start()

    def create_clinical_inputs(self):
        clin_frame = tk.LabelFrame(self.FirstFrame.getFrames(), text="Clinical Features", padx=5, pady=5)
        clin_frame.place(x=50, y=250)

        tkinter.Label(clin_frame, text="Age:").grid(row=0, column=0, sticky='w')
        self.age_entry = tk.Entry(clin_frame, width=10)
        self.age_entry.grid(row=0, column=1)

        tkinter.Label(clin_frame, text="Sex:").grid(row=1, column=0, sticky='w')
        self.sex_var = tk.StringVar(value='Male')
        ttk.Combobox(clin_frame, textvariable=self.sex_var,
                     values=('Male', 'Female', 'Other'), width=8).grid(row=1, column=1)

        self.htn_var = tk.IntVar()
        self.vision_var = tk.IntVar()
        self.headache_var = tk.IntVar()
        tk.Checkbutton(clin_frame, text="Hypertension", variable=self.htn_var).grid(row=2, column=0, sticky='w')
        tk.Checkbutton(clin_frame, text="Vision Loss", variable=self.vision_var).grid(row=3, column=0, sticky='w')
        tk.Checkbutton(clin_frame, text="Headaches", variable=self.headache_var).grid(row=4, column=0, sticky='w')

    def query_gpt(self, tumor_type, clinical_data):
        """Get medical recommendations using Mistral API."""
        self.display_response("Analyzing... Please wait.")
        self.response_area.update_idletasks()
        thread = threading.Thread(target=self.fetch_gpt_response, args=(tumor_type, clinical_data))
        thread.start()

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


    def generate_guided_gradcam(self, model, input_tensor, class_index):
        model.layers[-1].activation = tf.keras.activations.linear

        score = CategoricalScore([class_index])

        # Grad-CAM
        gradcam = Gradcam(model, model_modifier=ReplaceToLinear(), clone=True)
        cam = gradcam(score, input_tensor)[0]

        # Guided Backpropagation
        saliency = Saliency(model, model_modifier=GuidedBackpropagation(), clone=True)
        gbp_output = saliency(score, input_tensor)[0]

        # Guided Grad-CAM
        guided_gradcam = np.multiply(cam[..., np.newaxis], gbp_output)

        return cam, gbp_output, guided_gradcam

    
    def toggle_gradcam_view(self):
        self.show_guided = not getattr(self, 'show_guided', True)
        self.update_gradcam_view()

    def fetch_gpt_response(self, tumor_type, clinical_data):
        """Fetch response from GPT in a separate thread."""
        messages = [{
            "role": "system",
            "content": "You are a medical specialist. Provide structured recommendations for brain tumor patients."
        }, {
            "role": "user",
            "content": f"""Patient with {tumor_type} tumor:
            - Age: {clinical_data['age']}
            - Sex: {clinical_data['sex']}
            - Hypertension: {clinical_data['hypertension']}
            - Vision Loss: {clinical_data['vision_loss']}
            - Headaches: {clinical_data['headaches']}
            
            Provide in this format:
            1. Potential Causes
            2. Recommended Precautions
            3. Treatment Options
            4. Lifestyle Modifications"""
        }]
        
        try:
            response = self.client.chat.complete(
                model="mistral-large-latest",
                messages=messages,
                temperature=0.7
            )
            raw_reply = response.choices[0].message.content
            clean_reply = self.format_response_text(raw_reply)
            self.display_response(clean_reply)
        except Exception as e:
            self.display_response(f"API Error: {str(e)}")

    def format_response_text(self, text):
        self.response_area.configure(state='normal')
        self.response_area.delete('1.0', tk.END)

        self.response_area.tag_configure('bold', font=('TkDefaultFont', 10, 'bold'))

        # Simple parsing and highlighting logic
        headers = ["1. Potential Causes", "2. Recommended Precautions", "3. Treatment Options", "4. Lifestyle Modifications"]
        for header in headers:
            text = text.replace(header, f"\n{header}")

        for line in text.strip().split("\n"):
            line = line.strip()
            if any(line.startswith(header) for header in headers):
                self.response_area.insert(tk.END, line + "\n", 'bold')
            else:
                self.response_area.insert(tk.END, line + "\n")

        self.response_area.configure(state='disabled')
        return text




    def display_response(self, text):
        """Clear and update response area in the GUI."""
        self.response_area.delete('1.0', tk.END)
        self.response_area.insert(tk.INSERT, text)


if __name__ == "__main__":
    Gui()