import os
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

# Ultralytics YOLOv8
from ultralytics import YOLO


def get_resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


# Load YOLOv8 Detection Model
model_path = get_resource_path("yolov8n.pt")
try:
    model = YOLO(model_path)
except Exception:
    model = YOLO("yolov8n.pt")

selected_image = None
image_path = ""


def upload_image():
    global selected_image, image_path

    filetypes = (
        ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"),
        ("All Files", "*.*")
    )

    filename = filedialog.askopenfilename(
        title="Select Image to Analyze",
        filetypes=filetypes
    )

    if not filename:
        return

    image_path = filename
    file_label.config(text=os.path.basename(filename), fg="#1E293B")

    image = Image.open(filename)
    width, height = image.size
    size_label.config(text=f"{width} × {height} px", fg="#1E293B")

    preview = image.copy()
    preview.thumbnail((340, 340))

    photo = ImageTk.PhotoImage(preview)
    image_label.config(image=photo, text="")
    image_label.image = photo

    prediction_label.config(text="Ready to Detect", fg="#64748B")
    confidence_label.config(text="0 %")
    progress["value"] = 0
    result_box.delete("1.0", tk.END)

    detect_btn.config(state="normal", bg="#16A34A")
    status.config(text="● Image loaded successfully", fg="#059669")


def detect_image():
    global image_path

    if not image_path:
        messagebox.showwarning("Warning", "Please select an image first!")
        return

    try:
        status.config(text="⏳ Processing image with YOLOv8...", fg="#2563EB")
        root.update_idletasks()

        # Run Object Detection
        results = model(image_path)
        result = results[0]

        # Process Bounding Boxes & Render Annotated Image
        annotated_frame = result.plot()
        
        # Convert BGR to RGB image for Tkinter
        annotated_image = Image.fromarray(annotated_frame[..., ::-1])
        preview = annotated_image.copy()
        preview.thumbnail((340, 340))

        photo = ImageTk.PhotoImage(preview)
        image_label.config(image=photo, text="")
        image_label.image = photo

        # Parse Detected Boxes
        boxes = result.boxes
        if len(boxes) == 0:
            prediction_label.config(text="No Objects Found", fg="#DC2626")
            confidence_label.config(text="0 %")
            progress["value"] = 0
            result_box.delete("1.0", tk.END)
            result_box.insert(tk.END, "No identifiable objects detected.")
            status.config(text="● Detection complete: 0 objects found", fg="#64748B")
            return

        # Get Highest Confidence Detection
        top_conf, top_idx = boxes.conf.max().item(), boxes.conf.argmax().item()
        top_cls_id = int(boxes.cls[top_idx].item())
        top_label = result.names[top_cls_id].title()

        prediction_label.config(text=top_label, fg="#2563EB")
        confidence_label.config(text=f"{top_conf * 100:.1f} %")
        progress["value"] = top_conf * 100

        # List all detected objects in Text Box
        result_box.delete("1.0", tk.END)
        result_box.insert(tk.END, f"  TOTAL OBJECTS DETECTED: {len(boxes)}\n")
        result_box.insert(tk.END, "  " + "─" * 32 + "\n")

        for i, box in enumerate(boxes, start=1):
            cls_id = int(box.cls[0].item())
            cls_name = result.names[cls_id].title()
            conf = box.conf[0].item() * 100
            result_box.insert(tk.END, f"  {i:<2}. {cls_name:<18} {conf:.1f}%\n")

        status.config(text="● Object detection completed successfully", fg="#059669")

    except Exception as e:
        messagebox.showerror("Detection Error", f"An error occurred:\n{str(e)}")
        status.config(text="✖ Error during object detection", fg="#DC2626")


def clear_data():
    global image_path
    image_path = ""
    image_label.config(
        image="", 
        text="📁 Click 'Upload Image'\nto load preview"
    )
    image_label.image = None
    file_label.config(text="None", fg="#94A3B8")
    size_label.config(text="---", fg="#94A3B8")
    prediction_label.config(text="Waiting...", fg="#94A3B8")
    confidence_label.config(text="0 %")
    progress["value"] = 0
    result_box.delete("1.0", tk.END)
    detect_btn.config(state="disabled", bg="#94A3B8")
    status.config(text="● System Ready", fg="#475569")


# ==========================================
# Modern GUI Setup
# ==========================================

root = tk.Tk()
root.title("AI Vision Studio | Object Detector")
root.geometry("950x680")
root.resizable(False, False)
root.configure(bg="#F1F5F9")

# TTK Progress Bar Style Configuration
style = ttk.Style()
style.theme_use('default')
style.configure(
    "Custom.Horizontal.TProgressbar", 
    thickness=10, 
    troughcolor="#E2E8F0", 
    background="#2563EB", 
    borderwidth=0
)

# Header Section
header_frame = tk.Frame(root, bg="#F1F5F9")
header_frame.pack(fill="x", padx=30, pady=(15, 5))

title = tk.Label(
    header_frame, 
    text="AI Vision Studio", 
    font=("Segoe UI", 20, "bold"), 
    bg="#F1F5F9", 
    fg="#0F172A"
)
title.pack(anchor="w")

subtitle = tk.Label(
    header_frame, 
    text="Real-Time Object Detection Engine (YOLOv8)  •  Developed by Sandleen Fatima", 
    font=("Segoe UI", 9), 
    bg="#F1F5F9", 
    fg="#64748B"
)
subtitle.pack(anchor="w")


# Central Card Container
main_frame = tk.Frame(root, bg="white", bd=1, relief="solid")
main_frame.configure(highlightbackground="#E2E8F0", highlightthickness=1, bd=0)
main_frame.pack(padx=30, pady=10, fill="both", expand=True)


# Left Frame - Image Dropzone Panel
preview_frame = tk.Frame(main_frame, bg="#F8FAFC", width=360, height=380, bd=1, relief="solid")
preview_frame.configure(highlightbackground="#E2E8F0", highlightthickness=1, bd=0)
preview_frame.pack(side="left", padx=20, pady=20)
preview_frame.pack_propagate(False)

image_label = tk.Label(
    preview_frame, 
    text="📁 Click 'Upload Image'\nto load preview", 
    font=("Segoe UI", 11), 
    bg="#F8FAFC", 
    fg="#94A3B8",
    justify="center"
)
image_label.pack(expand=True)


# Right Frame - Intelligence Dashboard
info_frame = tk.Frame(main_frame, bg="white")
info_frame.pack(side="right", fill="both", expand=True, padx=(0, 20), pady=20)

# File Name
tk.Label(info_frame, text="SELECTED FILE", font=("Segoe UI", 8, "bold"), bg="white", fg="#64748B").pack(anchor="w")
file_label = tk.Label(info_frame, text="None", font=("Segoe UI", 10), bg="white", fg="#94A3B8")
file_label.pack(anchor="w", pady=(0, 12))

# Image Size
tk.Label(info_frame, text="DIMENSIONS", font=("Segoe UI", 8, "bold"), bg="white", fg="#64748B").pack(anchor="w")
size_label = tk.Label(info_frame, text="---", font=("Segoe UI", 10), bg="white", fg="#94A3B8")
size_label.pack(anchor="w", pady=(0, 12))

# Top Detection
tk.Label(info_frame, text="PRIMARY DETECTION", font=("Segoe UI", 8, "bold"), bg="white", fg="#64748B").pack(anchor="w")
prediction_label = tk.Label(info_frame, text="Waiting...", font=("Segoe UI", 13, "bold"), bg="white", fg="#94A3B8")
prediction_label.pack(anchor="w", pady=(0, 8))

# Confidence
tk.Label(info_frame, text="CONFIDENCE LEVEL", font=("Segoe UI", 8, "bold"), bg="white", fg="#64748B").pack(anchor="w")

progress = ttk.Progressbar(info_frame, length=280, mode="determinate", style="Custom.Horizontal.TProgressbar")
progress.pack(anchor="w", pady=(4, 2))

confidence_label = tk.Label(info_frame, text="0 %", font=("Segoe UI", 9, "bold"), bg="white", fg="#059669")
confidence_label.pack(anchor="w", pady=(0, 12))

# Results Output Text Box
tk.Label(info_frame, text="DETECTION SUMMARY", font=("Segoe UI", 8, "bold"), bg="white", fg="#64748B").pack(anchor="w")
result_box = tk.Text(
    info_frame, 
    width=38, 
    height=6, 
    font=("Consolas", 9), 
    bg="#F8FAFC", 
    fg="#334155",
    bd=1, 
    relief="solid"
)
result_box.configure(highlightbackground="#E2E8F0", highlightthickness=1, bd=0)
result_box.pack(anchor="w", pady=(4, 0))


# Bottom Control Buttons Frame
button_frame = tk.Frame(root, bg="#F1F5F9")
button_frame.pack(pady=10)

upload_btn = tk.Button(
    button_frame, 
    text="Upload Image", 
    font=("Segoe UI", 10, "bold"), 
    command=upload_image, 
    bg="#2563EB", 
    fg="white", 
    activebackground="#1D4ED8",
    activeforeground="white",
    bd=0,
    width=16, 
    height=2,
    cursor="hand2"
)
upload_btn.grid(row=0, column=0, padx=8)

detect_btn = tk.Button(
    button_frame, 
    state="disabled", 
    text="Detect Objects", 
    font=("Segoe UI", 10, "bold"), 
    command=detect_image, 
    bg="#94A3B8", 
    fg="white", 
    activebackground="#15803D",
    activeforeground="white",
    bd=0,
    width=16, 
    height=2,
    cursor="hand2"
)
detect_btn.grid(row=0, column=1, padx=8)

clear_btn = tk.Button(
    button_frame, 
    text="Clear All", 
    command=clear_data, 
    font=("Segoe UI", 10, "bold"), 
    bg="#EF4444", 
    fg="white", 
    activebackground="#DC2626",
    activeforeground="white",
    bd=0,
    width=16, 
    height=2,
    cursor="hand2"
)
clear_btn.grid(row=0, column=2, padx=8)


# Status Bar Footer
status_frame = tk.Frame(root, bg="#E2E8F0", height=25)
status_frame.pack(fill="x", side="bottom")

status = tk.Label(
    status_frame, 
    text="● System Ready", 
    font=("Segoe UI", 9), 
    anchor="w", 
    bg="#E2E8F0", 
    fg="#475569", 
    padx=15
)
status.pack(fill="x")


root.mainloop()