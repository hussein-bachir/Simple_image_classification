# 🏆 Sports Celebrity Image Classification

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0-red)
![Flask](https://img.shields.io/badge/Flask-2.0-lightgrey)

An end-to-end machine learning system that classifies photos of 5 sports personalities (Cristiano Ronaldo, Lionel Messi, LeBron James, Novak Djokovic, Paolo Maldini) using classical computer vision and machine learning.

## 🎯 Features

- **Face detection and filtering:** OpenCV Haar cascades crop the face and keep only images where both eyes are detected
- **Feature engineering:** raw 32×32 pixels combined with a db1 wavelet-transform image (4,096 features per image)
- **Model comparison:** SVM, logistic regression and random forest, tuned with 5-fold grid search
- **Web interface:** drag-and-drop page that sends the image to the API
- **API:** Flask endpoint (`/classify_image`) that returns the predicted player and class probabilities

## 📊 Results

After face filtering, the dataset has 168 images, split into 126 for training and 42 for testing.

| Model | 5-fold CV accuracy (training set) | Test accuracy (42 images) |
|---|---|---|
| **SVM (linear, C=1)**, saved model | **85.7%** | 76.2% |
| Logistic regression (C=1) | 82.6% | 81.0% |
| Random forest (10 trees) | 62.0% | not measured |

The test set is small, so test accuracy can move by several points with a different split. Inference time was not measured.

## 🚀 Running it

```bash
pip install opencv-python PyWavelets scikit-learn joblib flask numpy
cd server
python server.py        # starts the API on http://127.0.0.1:5000
```

Then open `UI/app.html` in a browser and drop in a photo. The training notebook is `model/sports_person_classifier_model.ipynb`.

<img width="3840" height="1886" alt="Screenshot (11)" src="https://github.com/user-attachments/assets/97cb5255-15e7-4ca9-a543-a160251a5488" />
