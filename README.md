# 🧠 MRI Brain Tumor Detection with YOLO26s & CLAHE

A prototype web interface application (Streamlit) designed to detect brain tumors in Magnetic Resonance Imaging (MRI) scans. This system integrates a state-of-the-art End-to-End Object Detection architecture (NMS-free YOLO26s) with the **CLAHE** (Contrast Limited Adaptive Histogram Equalization) image contrast enhancement preprocessing algorithm.

This project was developed as part of a research experiment (Undergraduate Thesis) to evaluate the model's performance trade-off (mAP vs. Recall) across various levels of medical image contrast intensity.

## ✨ Key Features

- **🩺 4-Class Diagnostic Detection:** Capable of classifying and localizing *Glioma*, *Meningioma*, *Pituitary* tumors, and healthy tissues (*No Tumor*).
- **🎛️ Dynamic Model Variations:** Users can seamlessly switch between the *Baseline* (Unprocessed) model and 5 CLAHE model variants (ClipLimit 1.0 to 3.0) in real-time.
- **🔍 Visual Comparison (Ground Truth vs. Prediction):** Provides a feature to upload `.txt` annotation labels to directly compare the accuracy of the model's predicted bounding boxes (Green) against the original radiologist's diagnosis (Red).
- **⚙️ Interactive Configuration:** Adjustable *Confidence Threshold* slider to fine-tune detection sensitivity.
- **⚡ Fast & Lightweight Execution:** Image processing and inference are optimized for a CPU-friendly environment, ensuring low-latency deployment on standard workstations.

## 🛠️ Technologies Used

- **Web Framework:** [Streamlit](https://streamlit.io/)
- **Deep Learning / Object Detection:** [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (YOLO26s Architecture)
- **Computer Vision & Image Processing:** OpenCV (*Headless* version) & Pillow
- **Data Manipulation:** NumPy

## 📂 Directory Structure

Ensure your local repository has the following structure before running the application:

```text
├── Models/
│   ├── YOLO26_Unprocessed.pt
│   ├── YOLO26_CLAHE_Clip1.0.pt
│   ├── YOLO26_CLAHE_Clip1.5.pt
│   ├── YOLO26_CLAHE_Clip2.0.pt
│   ├── YOLO26_CLAHE_Clip2.5.pt
│   └── YOLO26_CLAHE_Clip3.0.pt
├── app.py
├── requirements.txt
└── README.md
```

## 🚀 Installation Guide (Local Environment)

If you wish to run this application on a local computer (e.g., a medical workstation or hospital intranet), follow these steps:

1. **Clone this repository:**
   ```bash
   git clone [https://github.com/your-username/repository-name.git](https://github.com/your-username/repository-name.git)
   cd repository-name
   ```

2. **(Optional) Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # For Linux/Mac
   venv\Scripts\activate     # For Windows
   ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   The application will automatically open in your default browser at `http://localhost:8501`.

## 💡 How to Use

1. Open the application in your browser.
2. On the left sidebar, adjust the **Confidence Threshold** and select the **Model Variant** you want to test.
3. Upload an MRI brain image in `.jpg`, `.jpeg`, or `.png` format.
4. (Optional) Upload the corresponding `.txt` file containing YOLO coordinates to visualize the *Ground Truth* bounding boxes.
5. Click the **"Eksekusi Prediksi & Bandingkan"** (Execute Prediction & Compare) button.
6. Scroll down to see the localization comparison results and detailed confidence percentages from the model.

## 📝 License & Disclaimer

This project was created purely for academic and research purposes. It is strictly prohibited to use this medical dataset or model for real-world medical (clinical) decision-making without thorough validation and supervision from certified medical professionals.