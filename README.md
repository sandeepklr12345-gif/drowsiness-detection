# NeuroDrive AI Assistant

NeuroDrive analyzes one face in a local webcam feed or an uploaded video. The Streamlit dashboard opens two monitors.

| Feature | Current behavior |
|---|---|
| Drowsiness monitoring | Measures eye aspect ratio from 68-point dlib landmarks. Displays closure duration and requests an audible alert after 1.5 seconds of continuous closure below 0.25 EAR. Browser autoplay settings can affect sound. |
| Facial expression and fatigue cues | Runs the same eye monitor alongside a trained seven-class FER2013 expression classifier. Both measurements appear beside the video. |
| Missing or multiple faces | Reports tracking unavailable and resets the closure timer. Observation gaps over one second also reset the timer. |
| Voice fatigue and combined risk score | Planned. The implemented fatigue indicator is sustained eye closure. |

## Run locally

Use Python 3.11. The dlib installation may require CMake and a C++ compiler.

```shell
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run

```shell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open either monitor, choose **Local webcam** or **Upload a video**, and select **Start**. The webcam belongs to the machine running Streamlit. Video uploads accept MP4, AVI and MOV containers with codecs supported by the local OpenCV installation. Upload timing uses frame number divided by the reported frame rate and assumes constant frame rate.

## Model and evaluation

The packaged model in `models/expression.npz` uses histogram of oriented gradients from equalized 48-by-48 face crops and a linear support vector classifier. Its outputs are angry, disgust, fear, happy, neutral, sad and surprise. The application loads the trained weights directly.

| Original FER2013 split | Result |
|---|---|
| Training | 28,709 labeled face crops |
| Held-out test | 7,178 labeled face crops |
| Accuracy | 45.42% |
| Macro F1 | 0.3848 |
| Recall for happy / fear / disgust | 78.07% / 18.16% / 10.81% |

These results measure classification on cropped FER images. In-camera accuracy and fatigue detection accuracy remain unmeasured. The eye-closure alert uses an engineering threshold. This prototype has no driver-safety validation.

To reproduce training, place the original FER2013 JPG directories under `fer2013/train/<class>` and `fer2013/test/<class>`. The images are required only for retraining. Running the trainer replaces the expression weights.

```shell
python -m pip install scikit-learn==1.9.0
python filter_fer_folders.py
python -m unittest test_fatigue
```

See [project status](STATUS.md) for verification details.

## Author

[Sandeep K](https://github.com/sandeepklr12345-gif)
