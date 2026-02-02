# Rotus - Real-Time Object Tracking System

Real-time object detection using **ZED 2i camera** and **Google Coral USB Accelerator** on Raspberry Pi 5.

## 🚀 Features

- Real-time object detection with high FPS
- Google Coral Edge TPU acceleration
- ZED 2i 3D depth camera (UVC mode)
- Bounding boxes with labels and confidence scores
- Live FPS display
- VNC / HDMI visual output

## 🧠 Model

- **SSD MobileNet V2** (INT8 quantized)
- **COCO dataset** (90 classes)
- Edge TPU optimized `.tflite` format

## 📥 Download Model

```bash
mkdir -p models
cd models
wget https://github.com/google-coral/test_data/raw/master/ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite
wget https://github.com/google-coral/test_data/raw/master/coco_labels.txt
cd ..
```

## 📁 Project Structure

```
Rotus/
├── models/
│   ├── ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite
│   └── coco_labels.txt
├── src/
│   └── zed_coral_live.py
├── assets/
├── README.md
├── requirements.txt
└── .gitignore
```

## 🧰 Hardware Requirements

- **Raspberry Pi 5** (or Pi 4)
- **Google Coral USB Accelerator**
- **ZED 2i stereo camera**
- USB 3.0 port
- Proper USB-C **data** cable (for Coral TPU)
- 4GB+ RAM recommended

## 🖥️ Software Requirements

- Ubuntu / Raspberry Pi OS (64-bit)
- Python 3.8 or 3.9
- Edge TPU runtime

## 🔧 Installation

### 1️⃣ Install Edge TPU Runtime

```bash
echo "deb https://packages.cloud.google.com/apt coral-edgetpu-stable main" | sudo tee /etc/apt/sources.list.d/coral-edgetpu.list
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo apt-key add -
sudo apt update
sudo apt install libedgetpu1-std
```

### 2️⃣ Create Virtual Environment

```bash
python3.8 -m venv coral-env
source coral-env/bin/activate
```

### 3️⃣ Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4️⃣ Download Models

```bash
mkdir -p models
cd models
wget https://github.com/google-coral/test_data/raw/master/ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite
wget https://github.com/google-coral/test_data/raw/master/coco_labels.txt
cd ..
```

## ▶️ Run

```bash
python src/zed_coral_live.py
```

> ⚠️ Use VNC or HDMI display to see bounding boxes.

Press **'q'** or **ESC** to exit.

## 📸 Output

- Live video stream from ZED 2i camera
- Green bounding boxes around detected objects
- Labels with confidence scores
- Real-time FPS counter (red text, top-left)

## 🧪 Troubleshooting

### Coral TPU not detected

```bash
lsusb | grep "Global Unichip"
```

Should show: `Bus XXX Device XXX: ID 1a6e:089a Global Unichip Corp.`

If not detected:

- Check USB-C cable (must be **data** cable, not charging-only)
- Try different USB 3.0 port
- Reinstall Edge TPU runtime

### ZED camera not opening

```bash
v4l2-ctl --list-devices
```

Should show ZED camera. If not:

- Enable UVC mode in ZED settings
- Check USB connection
- Update camera firmware

### Python version issues

- Python 3.9+ may cause compatibility issues
- Use Python 3.8 for best stability

## 🎯 Detected Objects (COCO Classes)

The model can detect 90 object classes including:

- **Person**
- **Vehicles**: car, truck, bus, motorcycle, bicycle
- **Animals**: dog, cat, bird, horse, cow, etc.
- **Indoor objects**: chair, couch, TV, laptop, keyboard, mouse
- **Food**: banana, apple, sandwich, pizza, etc.

[Full COCO labels list](models/coco_labels.txt)

## 🔮 Future Enhancements

- [ ] Add depth estimation using ZED stereo
- [ ] Object tracking with unique IDs
- [ ] Distance measurement to detected objects
- [ ] Web interface for remote monitoring
- [ ] Save detection results to file
- [ ] Custom model training support

## 📜 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- [Google Coral](https://coral.ai/) - Edge TPU accelerator
- [Stereolabs](https://www.stereolabs.com/) - ZED camera
- [TensorFlow Lite](https://www.tensorflow.org/lite) - Model optimization

---

**Built with ❤️ on Raspberry Pi 5**
