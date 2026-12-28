# Snake Lens

Cross-platform snake species classifier for:

- Indian Cobra
- Russell's Viper
- Indian Python
- Others

The site works in any modern browser on **Windows, Linux, Android, and iOS**.

Live camera preview is supported on `localhost` or HTTPS. On phones/tablets opened through a local network URL such as `http://192.168.x.x:8000`, use **Take photo** or **Upload photo**; those use the device's native picker/camera and work across modern mobile browsers.

For other users to see a real browser camera permission prompt from their own devices, host the app on HTTPS. Local network `http://` pages cannot trigger live camera permission in most browsers.

## Quick start

```bash
pip install -r requirements.txt
python serve.py
```

Then open:

- On this computer: `http://127.0.0.1:8000/`
- On phone/tablet on the same Wi-Fi: use the network URL printed in the terminal

Windows shortcuts:

- `start_site.bat`
- `start_site.ps1`

Linux/macOS:

```bash
chmod +x start_site.sh
./start_site.sh
```

Docker:

```bash
docker build -t snake-lens .
docker run --rm -p 8000:8000 snake-lens
```

## How it works

1. The browser loads the ONNX model for on-device predictions.
2. If the Python server is running, predictions use the trained Keras model through `/predict`.
3. The app can be installed as a PWA from Chrome, Edge, or Android.

## Improve model accuracy

Your current model already reaches strong validation performance on the dataset when served correctly. If real-world photos still look wrong:

1. Add more photos per class, especially confused pairs:
   - Russell's Viper vs Indian Python
   - Indian Cobra vs Others
2. Retrain with fine-tuning:

```bash
python train_cnn.py --data dataset --epochs 30 --batch-size 16 --image-size 224 --fine-tune
```

3. Export the browser model again:

```bash
python export_tfjs.py
```

4. Evaluate:

```bash
python evaluate_model.py
```

## Dataset layout

```text
dataset/
  Indian Cobra/
  Russell's Viper/
  Indian Python/
  Others/
```

## Safety

This app is an identification aid only. Never approach or handle a snake based only on an app prediction.
